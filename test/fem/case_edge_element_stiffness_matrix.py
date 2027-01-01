"""Valid positive-definite tetrahedral Jacobians and scalar coefficients."""
import numpy as np


CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (7,), (257,)]


def _rotation():
    c, s = np.cos(0.37), np.sin(0.37)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return rz @ rx


def make(shape, dtype, seed, params):
    from emkernels.workloads import Case
    dt = np.dtype(dtype)
    if len(shape) != 1 or int(shape[0]) <= 0:
        raise ValueError('expected one positive element count')
    if dt.name not in DTYPES:
        raise ValueError('expected float32 or float64')
    if not isinstance(params, dict) or params:
        raise ValueError('edge_element_stiffness_matrix takes no host parameters')
    m = int(shape[0])
    rng = np.random.default_rng(seed)
    a = np.zeros((m, 3, 3), dtype=np.float64)
    scale = rng.uniform(0.8, 1.6, size=(m, 3))
    for i in range(3):
        a[:, i, i] = scale[:, i]
    off = rng.uniform(-0.12, 0.12, size=(m, 3, 3))
    for i in range(3):
        off[:, i, i] = 0.0
    a += off
    jac = np.einsum('ij,njk->nik', _rotation(), a)
    jacobian = np.ascontiguousarray(jac.transpose(1, 2, 0), dtype=dt)
    coefficient = np.ascontiguousarray(rng.uniform(0.5, 2.5, size=(m,)), dtype=dt)
    return Case(str(tuple(shape)) + '/' + dt.name + '/seed=' + str(seed),
                {'jacobian': jacobian, 'beta': coefficient}, {})
