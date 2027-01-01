"""Fixed 4-point degree-2 tetrahedral quadrature on vertices (4,3,M); packed points/weights quad (7,4,M)."""
import numpy as np
import math

from .._basic import apply


def _numpy(vertices):
    dtype = vertices.dtype
    a = dtype.type((5.0 + 3.0 * math.sqrt(5.0)) / 20.0)
    b = dtype.type((5.0 - math.sqrt(5.0)) / 20.0)
    p = vertices
    s = p.sum(axis=0)
    j0 = p[1] - p[0]
    j1 = p[2] - p[0]
    j2 = p[3] - p[0]
    det = (j0[0]*(j1[1]*j2[2]-j1[2]*j2[1])
           - j1[0]*(j0[1]*j2[2]-j2[1]*j0[2])
           + j2[0]*(j0[1]*j1[2]-j1[1]*j0[2]))
    out = np.empty((7, 4, p.shape[2]), dtype=dtype)
    delta = a - b
    for q in range(4):
        out[0:3, q] = b * s + delta * p[q]
    out[3:7] = (det * dtype.type(1.0 / 24.0))[None, None, :]
    return out



def element_quadrature(vertices, *, backend=None, implementation='default'):
    return apply('fem.element_quadrature', (vertices,),
                 ((4, 3),), 1, (7, 4),
                 dict(), _numpy, backend, implementation)
