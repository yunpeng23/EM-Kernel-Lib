"""MT phase tensor Phi = X^{-1} Y from packed complex impedance z (2,2,2,N)."""
import numpy as np

from .._basic import apply

OP = 'geophysics.phase_tensor'


def _numpy(z):
    dtype = z.dtype
    one = dtype.type(1)
    scale = np.max(np.abs(z), axis=(0, 1, 2))
    scale = np.where(scale == 0, one, scale)
    zs = z / scale
    x00 = zs[0, 0, 0]
    x01 = zs[0, 0, 1]
    x10 = zs[0, 1, 0]
    x11 = zs[0, 1, 1]
    y00 = zs[1, 0, 0]
    y01 = zs[1, 0, 1]
    y10 = zs[1, 1, 0]
    y11 = zs[1, 1, 1]
    inv_det = one / (x00 * x11 - x01 * x10)
    out = np.empty((2, 2, z.shape[3]), dtype=dtype)
    out[0, 0] = (x11 * y00 - x01 * y10) * inv_det
    out[0, 1] = (x11 * y01 - x01 * y11) * inv_det
    out[1, 0] = (x00 * y10 - x10 * y00) * inv_det
    out[1, 1] = (x00 * y11 - x10 * y01) * inv_det
    return out


def phase_tensor(z, *, backend=None, implementation='default'):
    """Return real phase tensor (2,2,N) without modifying inputs."""
    return apply(
        OP,
        (z,),
        ((2, 2, 2),),
        1,
        (2, 2),
        {},
        _numpy,
        backend,
        implementation,
    )
