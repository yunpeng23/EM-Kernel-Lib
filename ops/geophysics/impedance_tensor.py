"""Magnetotelluric impedance tensor Z = E H^{-1} from two polarizations.

e: (2,2,2,N) E phasors (V/m), h: (2,2,2,N) H phasors (A/m), both float32/float64
C-contiguous planar [Re/Im][polarization 0,1][component x,y][site] with e^{+i omega t}
and SI units. Returns a new (2,2,2,N) impedance Z (Ohm) [Re/Im][row x,y][col x,y][site].
Caller guarantees H is finite and well-conditioned with det(H) != 0; no regularization,
pseudo-inverse or noise processing is performed. Non-inplace.
CUDA uses cuda_b256 via ops/_basic.apply; NumPy uses the vectorized NumPy path.
"""

import numpy as np

from .._basic import apply

OP = 'geophysics.impedance_tensor'


def _numpy(e, h):
    dtype = e.dtype
    cdtype = np.complex64 if dtype == np.dtype('float32') else np.complex128
    ec = (e[0].astype(cdtype) + cdtype(1j) * e[1]).astype(cdtype, copy=False)
    hc = (h[0].astype(cdtype) + cdtype(1j) * h[1]).astype(cdtype, copy=False)
    # hc, ec have axes (polarization, component, site). Transpose to (site, component, polarization).
    hm = np.transpose(hc, (2, 1, 0))
    em = np.transpose(ec, (2, 1, 0))
    # Solve H^T X = E^T and set Z = X^T, equivalent to Z = E H^{-1}.
    zm = np.linalg.solve(np.swapaxes(hm, 1, 2), np.swapaxes(em, 1, 2))
    zm = np.swapaxes(zm, 1, 2)
    zc = np.transpose(zm, (1, 2, 0))
    out = np.empty((2, 2, 2, e.shape[-1]), dtype=dtype)
    out[0] = zc.real
    out[1] = zc.imag
    return out


def impedance_tensor(e, h, *, backend=None, implementation='default'):
    """Return impedance tensor Z = E H^{-1} for two polarizations without modifying inputs."""
    return apply(
        OP,
        (e, h),
        ((2, 2, 2), (2, 2, 2)),
        1,
        (2, 2, 2),
        {},
        _numpy,
        backend,
        implementation,
    )
