"""Pointwise time-averaged loss power density q for peak phasors (W/m^3)."""
import numpy as np

from .._basic import apply

OP = 'postprocess.electromagnetic_loss_density'


def _numpy(e, h, sigma_e, sigma_m):
    electric = np.sum(sigma_e * (e[0] * e[0] + e[1] * e[1]), axis=0)
    magnetic = np.sum(sigma_m * (h[0] * h[0] + h[1] * h[1]), axis=0)
    return 0.5 * (electric + magnetic)


def electromagnetic_loss_density(e, h, sigma_e, sigma_m, *,
                                 backend=None, implementation='default'):
    """Return q = 0.5 * sum_c [sigma_e,c |E_c|^2 + sigma_m,c |H_c|^2].

    e and h are (2,3,nx,ny,nz) [Re/Im][x,y,z] peak phasors (V/m and A/m);
    sigma_e and sigma_m are (3,nx,ny,nz) real loss coefficients (S/m and ohm/m).
    All four arrays must share float32/float64 dtype, be C-contiguous and live
    on the active backend/CUDA device. Output is a new C-contiguous
    (nx,ny,nz) array of the input dtype. Inputs are never modified. Callers
    guarantee finite values and sigma_e, sigma_m >= 0 (not scanned on the hot
    path). CUDA runs asynchronously on the current stream without sync.
    """
    return apply(
        OP,
        (e, h, sigma_e, sigma_m),
        ((2, 3), (2, 3), (3,), (3,)),
        3,
        (),
        {},
        _numpy,
        backend,
        implementation,
    )
