"""Lowest-order Nedelec edge-basis values at four fixed quadrature points."""
import numpy as np

from .._basic import apply


def _reference_w():
    root = np.sqrt(5.0)
    a = (5.0 + 3.0 * root) / 20.0
    b = (5.0 - root) / 20.0
    w = np.empty((6, 3, 4), dtype=np.float64)
    for q in range(4):
        l = np.full(4, b, dtype=np.float64)
        l[q] = a
        l0, l1, l2, l3 = l
        w[0, :, q] = (l0 + l1, l1, l1)
        w[1, :, q] = (l2, l0 + l2, l2)
        w[2, :, q] = (l3, l3, l0 + l3)
        w[3, :, q] = (-l2, l1, 0.0)
        w[4, :, q] = (-l3, 0.0, l1)
        w[5, :, q] = (0.0, -l3, l2)
    return w


def _numpy(jacobian):
    jac = np.asarray(jacobian, dtype=np.float64)
    a00, a01, a02 = jac[0, 0], jac[0, 1], jac[0, 2]
    a10, a11, a12 = jac[1, 0], jac[1, 1], jac[1, 2]
    a20, a21, a22 = jac[2, 0], jac[2, 1], jac[2, 2]
    det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20)
    b = np.empty((3, 3, jac.shape[2]), dtype=np.float64)
    b[0, 0] = (a11 * a22 - a12 * a21) / det
    b[1, 0] = (a12 * a20 - a10 * a22) / det
    b[2, 0] = (a10 * a21 - a11 * a20) / det
    b[0, 1] = (a02 * a21 - a01 * a22) / det
    b[1, 1] = (a00 * a22 - a02 * a20) / det
    b[2, 1] = (a01 * a20 - a00 * a21) / det
    b[0, 2] = (a01 * a12 - a02 * a11) / det
    b[1, 2] = (a02 * a10 - a00 * a12) / det
    b[2, 2] = (a00 * a11 - a01 * a10) / det
    return np.einsum('jin,ejq->eiqn', b, _reference_w())


def nedelec_basis(jacobian, *, backend=None, implementation='default'):
    return apply('fem.nedelec_basis', (jacobian,), ((3, 3),), 1, (6, 3, 4), {},
                 _numpy, backend, implementation)
