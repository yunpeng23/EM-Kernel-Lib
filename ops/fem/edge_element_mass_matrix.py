"""M^e_{ef,n} = (det J_n / 24) alpha_n sum_{q=0}^3 W_e(x_q) . W_f(x_q), 6x6 edge mass per tetrahedron."""
import numpy as np

from .._basic import apply

_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _numpy(jacobian, alpha):
    dtype = jacobian.dtype
    rd = dtype.type
    j = jacobian.transpose(2, 0, 1)
    m00 = j[:, 0, 0]
    m01 = j[:, 0, 1]
    m02 = j[:, 0, 2]
    m10 = j[:, 1, 0]
    m11 = j[:, 1, 1]
    m12 = j[:, 1, 2]
    m20 = j[:, 2, 0]
    m21 = j[:, 2, 1]
    m22 = j[:, 2, 2]
    det = (m00 * (m11 * m22 - m12 * m21)
           - m01 * (m10 * m22 - m12 * m20)
           + m02 * (m10 * m21 - m11 * m20))
    inv = np.empty_like(j)
    inv[:, 0, 0] = (m11 * m22 - m12 * m21)
    inv[:, 0, 1] = (m02 * m21 - m01 * m22)
    inv[:, 0, 2] = (m01 * m12 - m02 * m11)
    inv[:, 1, 0] = (m12 * m20 - m10 * m22)
    inv[:, 1, 1] = (m00 * m22 - m02 * m20)
    inv[:, 1, 2] = (m02 * m10 - m00 * m12)
    inv[:, 2, 0] = (m10 * m21 - m11 * m20)
    inv[:, 2, 1] = (m01 * m20 - m00 * m21)
    inv[:, 2, 2] = (m00 * m11 - m01 * m10)
    inv /= det[:, None, None]

    a = rd(0.58541019662496845)
    b = rd(0.13819660112501052)
    g = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=dtype)
    count = j.shape[0]
    mass = np.zeros((count, 6, 6), dtype=dtype)
    for q in range(4):
        lam = np.full(4, b, dtype=dtype)
        lam[q] = a
        w = np.empty((6, 3), dtype=dtype)
        for e, (va, vb) in enumerate(_EDGES):
            w[e] = lam[va] * g[vb] - lam[vb] * g[va]
        W = np.einsum('ea,nai->nei', w, inv)
        for e in range(6):
            for f in range(e, 6):
                dot = (W[:, e, 0] * W[:, f, 0]
                       + W[:, e, 1] * W[:, f, 1]
                       + W[:, e, 2] * W[:, f, 2])
                mass[:, e, f] += dot
                if e != f:
                    mass[:, f, e] += dot
    mass *= (det * alpha / rd(24.0))[:, None, None]
    return np.transpose(mass, (1, 2, 0))


def edge_element_mass_matrix(jacobian, alpha, *, backend=None, implementation='default'):
    return apply('fem.edge_element_mass_matrix', (jacobian, alpha),
                 ((3, 3), ()), 1, (6, 6), {},
                 _numpy, backend, implementation)
