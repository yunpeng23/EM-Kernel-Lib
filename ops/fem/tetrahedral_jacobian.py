"""Tetrahedral affine Jacobian J[i,a,n]=(p[a+1,i,n]-p[0,i,n]); vertices (4,3,M) -> jacobian (3,3,M)."""
import numpy as np


from .._basic import apply


def _numpy(vertices):
    return np.subtract(vertices[1:], vertices[0]).transpose(1, 0, 2)



def tetrahedral_jacobian(vertices, *, backend=None, implementation='default'):
    return apply('fem.tetrahedral_jacobian', (vertices,),
                 ((4, 3),), 1, (3, 3),
                 dict(), _numpy, backend, implementation)
