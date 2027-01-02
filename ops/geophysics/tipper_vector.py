"""MT tipper vector (Tzx, Tzy) from two-polarization magnetic fields."""
import numpy as np

from .._basic import apply

OP = 'geophysics.tipper_vector'


def _numpy(h_horizontal, h_vertical):
    dtype = h_horizontal.dtype
    one = dtype.type(1)
    zero = dtype.type(0)
    hx0r, hy0r = h_horizontal[0, 0, 0], h_horizontal[0, 0, 1]
    hx1r, hy1r = h_horizontal[0, 1, 0], h_horizontal[0, 1, 1]
    hx0i, hy0i = h_horizontal[1, 0, 0], h_horizontal[1, 0, 1]
    hx1i, hy1i = h_horizontal[1, 1, 0], h_horizontal[1, 1, 1]
    hz0r, hz1r = h_vertical[0, 0], h_vertical[0, 1]
    hz0i, hz1i = h_vertical[1, 0], h_vertical[1, 1]
    parts = (hx0r, hy0r, hx1r, hy1r, hx0i, hy0i, hx1i, hy1i,
             hz0r, hz1r, hz0i, hz1i)
    scale = np.maximum.reduce([np.abs(v) for v in parts])
    scale = np.where(scale > zero, scale, one)
    hx0r, hy0r, hx1r, hy1r, hx0i, hy0i, hx1i, hy1i, hz0r, hz1r, hz0i, hz1i = (
        v / scale for v in parts)
    dr = (hx0r * hy1r - hx0i * hy1i) - (hy0r * hx1r - hy0i * hx1i)
    di = (hx0r * hy1i + hx0i * hy1r) - (hy0r * hx1i + hy0i * hx1r)
    nxr = (hz0r * hy1r - hz0i * hy1i) - (hy0r * hz1r - hy0i * hz1i)
    nxi = (hz0r * hy1i + hz0i * hy1r) - (hy0r * hz1i + hy0i * hz1r)
    nyr = (hx0r * hz1r - hx0i * hz1i) - (hz0r * hx1r - hz0i * hx1i)
    nyi = (hx0r * hz1i + hx0i * hz1r) - (hz0r * hx1i + hz0i * hx1r)
    use_r = np.abs(dr) >= np.abs(di)
    dr_safe = np.where(use_r & (dr != zero), dr, one)
    di_safe = np.where((~use_r) & (di != zero), di, one)
    r_r = di / dr_safe
    r_i = dr / di_safe
    den_r = dr + di * r_r
    den_i = dr * r_i + di
    den_r_safe = np.where(use_r & (den_r != zero), den_r, one)
    den_i_safe = np.where((~use_r) & (den_i != zero), den_i, one)
    txr = np.where(use_r, (nxr + nxi * r_r) / den_r_safe,
                   (nxr * r_i + nxi) / den_i_safe)
    txi = np.where(use_r, (nxi - nxr * r_r) / den_r_safe,
                   (nxi * r_i - nxr) / den_i_safe)
    tyr = np.where(use_r, (nyr + nyi * r_r) / den_r_safe,
                   (nyr * r_i + nyi) / den_i_safe)
    tyi = np.where(use_r, (nyi - nyr * r_r) / den_r_safe,
                   (nyi * r_i - nyr) / den_i_safe)
    out = np.empty((2, 2, h_horizontal.shape[3]), dtype=dtype)
    out[0, 0] = txr
    out[0, 1] = tyr
    out[1, 0] = txi
    out[1, 1] = tyi
    return out


def tipper_vector(h_horizontal, h_vertical, *, backend=None, implementation='default'):
    """Return complex tipper planes (2,2,N) without modifying inputs."""
    return apply(
        OP,
        (h_horizontal, h_vertical),
        ((2, 2, 2), (2, 2)),
        1,
        (2, 2),
        {},
        _numpy,
        backend,
        implementation,
    )
