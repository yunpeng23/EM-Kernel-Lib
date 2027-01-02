"""Pointwise magnitude and principal phase (rad) of a two-plane phasor field."""
import numpy as np

from .._basic import apply

OP = 'postprocess.field_magnitude_phase'


def _numpy(u):
    magnitude = np.hypot(u[0], u[1])
    phase = np.arctan2(u[1], u[0])
    phase = np.where((u[0] == 0) & (u[1] == 0), 0, phase)
    return np.stack((magnitude, phase), axis=0)


def field_magnitude_phase(u, *, backend=None, implementation='default'):
    """Return out (2,nx,ny,nz) = [magnitude |u|, principal phase atan2 in rad].

    u is (2,nx,ny,nz) [Re/Im] with float32/float64 dtype and C-contiguous
    layout. out plane 0 is nonnegative magnitude and plane 1 is phase in
    (-pi, pi] (signed-zero branch +-pi on the negative real axis; exact
    (u_re, u_im) = (0, 0) maps to (0, 0)). Input is not modified and output
    does not alias u. Callers guarantee finite inputs (not scanned here).
    CUDA launches asynchronously on the current device and stream.
    """
    return apply(
        OP,
        (u,),
        ((2,),),
        3,
        (2,),
        {},
        _numpy,
        backend,
        implementation,
    )
