"""Apparent resistivity and impedance phase of MT Z_xy and Z_yx modes.

z: (2,2,2,N) float32/float64 C-contiguous planar tensor [Re/Im][row x,y][col x,y][site]
in Ohm, SI units, e^{+i omega t}. omega (rad/s) and mu (H/m) are positive finite host
scalars. Returns a new (2,2,N) array [quantity 0=rho_a (Ohm m), 1=phi (rad)][mode 0=xy, 1=yx][site].
Diagonal entries Z_xx and Z_yy are not read. Z_m = 0 yields (rho_a, phi) = (0, 0).
CUDA uses cuda_b256 via ops/_basic.apply; NumPy uses the vectorized NumPy path.
"""

import numpy as np

from .._basic import apply

OP = 'geophysics.apparent_resistivity'


def _rho_stable(xr, xi, sqrt_omega, sqrt_mu, dtype):
    # |Z|^2/(omega*mu) via max-component and sqrt-parameter scaling.
    m = np.maximum(np.abs(xr), np.abs(xi))
    ms = np.where(m != dtype.type(0), m, dtype.type(1))
    ar = xr / ms
    ai = xi / ms
    t = (m / sqrt_omega) / sqrt_mu
    return (ar * ar + ai * ai) * (t * t)


def _numpy(z, omega, mu):
    dtype = z.dtype
    sqrt_omega = dtype.type(np.sqrt(dtype.type(omega)))
    sqrt_mu = dtype.type(np.sqrt(dtype.type(mu)))
    zr = z[0]
    zi = z[1]
    xy_r = zr[0, 1]
    xy_i = zi[0, 1]
    yx_r = zr[1, 0]
    yx_i = zi[1, 0]
    rho_xy = _rho_stable(xy_r, xy_i, sqrt_omega, sqrt_mu, dtype)
    rho_yx = _rho_stable(yx_r, yx_i, sqrt_omega, sqrt_mu, dtype)
    phi_xy = np.arctan2(xy_i, xy_r)
    phi_yx = np.arctan2(yx_i, yx_r)
    phi_xy[(xy_r == 0) & (xy_i == 0)] = dtype.type(0)
    phi_yx[(yx_r == 0) & (yx_i == 0)] = dtype.type(0)
    out = np.empty((2, 2, z.shape[-1]), dtype=dtype)
    out[0, 0] = rho_xy
    out[0, 1] = rho_yx
    out[1, 0] = phi_xy
    out[1, 1] = phi_yx
    return out


def apparent_resistivity(z, omega, mu, *, backend=None, implementation='default'):
    """Return (rho_a, phi) for Z_xy and Z_yx without modifying z."""
    return apply(
        OP,
        (z,),
        ((2, 2, 2),),
        1,
        (2, 2),
        {'omega': omega, 'mu': mu},
        _numpy,
        backend,
        implementation,
    )
