"""Deterministic positive-Jacobian workload cases for fem.nedelec_basis_curl."""
import numpy as np

CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (7,), (257,)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    if len(shape) != 1 or int(shape[0]) < 1:
        raise ValueError('expected one positive spatial dimension')
    m = int(shape[0])
    dt = np.dtype(dtype)
    if dt.name not in DTYPES:
        raise ValueError('unsupported dtype')
    rng = np.random.default_rng(seed)
    lower = np.zeros((m, 3, 3), dtype=np.float64)
    upper = np.zeros((m, 3, 3), dtype=np.float64)
    diag = np.arange(3)
    lower[:, diag, diag] = rng.uniform(0.6, 1.4, size=(m, 3))
    upper[:, diag, diag] = rng.uniform(0.6, 1.4, size=(m, 3))
    for i in range(1, 3):
        for j in range(i):
            lower[:, i, j] = rng.uniform(-0.15, 0.15, size=m)
            upper[:, j, i] = rng.uniform(-0.15, 0.15, size=m)
    jac = np.ascontiguousarray(np.matmul(lower, upper).transpose(1, 2, 0), dtype=dt)
    p = dict(params or {})
    name = str(tuple(shape)) + '/' + dt.name + '/seed=' + str(seed)
    return Case(name, {'jacobian': jac}, p)
