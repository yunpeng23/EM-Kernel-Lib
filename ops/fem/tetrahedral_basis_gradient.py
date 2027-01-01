"""P1 tetrahedral physical gradients grad[i,k,n]=dN_i/dx_k from affine Jacobian (3,3,M)."""
import numpy as np


from .._basic import apply


def _numpy(jacobian):
    dtype = jacobian.dtype
    m00 = jacobian[0, 0]
    m01 = jacobian[0, 1]
    m02 = jacobian[0, 2]
    m10 = jacobian[1, 0]
    m11 = jacobian[1, 1]
    m12 = jacobian[1, 2]
    m20 = jacobian[2, 0]
    m21 = jacobian[2, 1]
    m22 = jacobian[2, 2]
    det = (m00*(m11*m22-m12*m21)
           - m01*(m10*m22-m12*m20)
           + m02*(m10*m21-m11*m20))
    invdet = dtype.type(1) / det
    inv00 = (m11*m22-m12*m21) * invdet
    inv01 = (m02*m21-m01*m22) * invdet
    inv02 = (m01*m12-m02*m11) * invdet
    inv10 = (m12*m20-m10*m22) * invdet
    inv11 = (m00*m22-m02*m20) * invdet
    inv12 = (m02*m10-m00*m12) * invdet
    inv20 = (m10*m21-m11*m20) * invdet
    inv21 = (m01*m20-m00*m21) * invdet
    inv22 = (m00*m11-m01*m10) * invdet
    out = np.empty((4, 3, jacobian.shape[2]), dtype=dtype)
    out[1, 0] = inv00
    out[1, 1] = inv01
    out[1, 2] = inv02
    out[2, 0] = inv10
    out[2, 1] = inv11
    out[2, 2] = inv12
    out[3, 0] = inv20
    out[3, 1] = inv21
    out[3, 2] = inv22
    out[0] = -(out[1] + out[2] + out[3])
    return out



def tetrahedral_basis_gradient(jacobian, *, backend=None, implementation='default'):
    return apply('fem.tetrahedral_basis_gradient', (jacobian,),
                 ((3, 3),), 1, (4, 3),
                 dict(), _numpy, backend, implementation)
