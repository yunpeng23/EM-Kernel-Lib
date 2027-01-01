"""Pointwise real Ohmic constitutive update J = sigma * E."""
from numbers import Real

import numpy as np

from .._basic import apply

OP = 'material.conductive_medium_update'



def _numpy(e, sigma):
    return np.stack((sigma * e[0], sigma * e[1], sigma * e[2]), axis=0)


def conductive_medium_update(e, sigma, *, backend=None, implementation='default'):
    """Return J = sigma * e without modifying any input array.

    e is (3,nx,ny,nz); sigma is (nx,ny,nz), both C-contiguous with the same
    dtype (float32/float64) and backend. Output is a new C-contiguous
    (3,nx,ny,nz) array of the input dtype. Callers guarantee finite values and
    sigma >= 0 (not scanned on the hot path). CUDA launches asynchronously on
    the current device and stream."""
    return apply(
        OP,
        (e, sigma),
        ((3,), ()),
        3,
        (3,),
        {},
        _numpy,
        backend,
        implementation,
    )
