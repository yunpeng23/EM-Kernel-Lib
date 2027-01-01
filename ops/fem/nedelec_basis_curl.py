"""Lowest-order Nedelec edge-basis curls on affine tetrahedra."""
import numpy as np

from .._basic import apply

_CURL_REF = np.array([
    [0.0, -2.0, 2.0],
    [2.0, 0.0, -2.0],
    [-2.0, 2.0, 0.0],
    [0.0, 0.0, 2.0],
    [0.0, -2.0, 0.0],
    [2.0, 0.0, 0.0],
], dtype=np.float64)


def _numpy(jacobian):
    jac = np.asarray(jacobian, dtype=np.float64)
    j00, j01, j02 = jac[0, 0], jac[0, 1], jac[0, 2]
    j10, j11, j12 = jac[1, 0], jac[1, 1], jac[1, 2]
    j20, j21, j22 = jac[2, 0], jac[2, 1], jac[2, 2]
    det = j00 * (j11 * j22 - j12 * j21) - j01 * (j10 * j22 - j12 * j20) + j02 * (j10 * j21 - j11 * j20)
    curl = np.einsum('ijn,ej->ein', jac, _CURL_REF)
    return curl / det[None, None, :]


def nedelec_basis_curl(jacobian, *, backend=None, implementation='default'):
    return apply('fem.nedelec_basis_curl', (jacobian,), ((3, 3),), 1, (6, 3), {},
                 _numpy, backend, implementation)
