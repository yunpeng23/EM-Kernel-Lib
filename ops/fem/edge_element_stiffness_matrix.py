"""K^e_{ef,n} = beta_n (det J_n / 6) C_{e,n} . C_{f,n}, 6x6 edge curl-curl stiffness per tetrahedron."""
import numpy as np

from .._basic import apply


def _numpy(jacobian, beta):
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
    s = rd(2.0) / det
    c = np.empty((j.shape[0], 6, 3), dtype=dtype)
    c[:, 0, 0] = s * (m02 - m01)
    c[:, 0, 1] = s * (m12 - m11)
    c[:, 0, 2] = s * (m22 - m21)
    c[:, 1, 0] = s * (m00 - m02)
    c[:, 1, 1] = s * (m10 - m12)
    c[:, 1, 2] = s * (m20 - m22)
    c[:, 2, 0] = s * (m01 - m00)
    c[:, 2, 1] = s * (m11 - m10)
    c[:, 2, 2] = s * (m21 - m20)
    c[:, 3, 0] = s * m02
    c[:, 3, 1] = s * m12
    c[:, 3, 2] = s * m22
    c[:, 4, 0] = -s * m01
    c[:, 4, 1] = -s * m11
    c[:, 4, 2] = -s * m21
    c[:, 5, 0] = s * m00
    c[:, 5, 1] = s * m10
    c[:, 5, 2] = s * m20

    count = j.shape[0]
    stiffness = np.zeros((count, 6, 6), dtype=dtype)
    for e in range(6):
        for f in range(e, 6):
            dot = (c[:, e, 0] * c[:, f, 0]
                   + c[:, e, 1] * c[:, f, 1]
                   + c[:, e, 2] * c[:, f, 2])
            stiffness[:, e, f] = dot
            if e != f:
                stiffness[:, f, e] = dot
    stiffness *= (beta * det / rd(6.0))[:, None, None]
    return np.transpose(stiffness, (1, 2, 0))


def edge_element_stiffness_matrix(jacobian, beta, *, backend=None, implementation='default'):
    return apply('fem.edge_element_stiffness_matrix', (jacobian, beta),
                 ((3, 3), ()), 1, (6, 6), {},
                 _numpy, backend, implementation)
