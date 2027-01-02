"""Deterministic positive-Jacobian workloads for fem.fem_field_recovery."""
import numpy as np

CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (7,), (257,)]


def _positive_jacobian(m, dtype, rng):
    lower = np.zeros((m, 3, 3), dtype=np.float64)
    upper = np.zeros((m, 3, 3), dtype=np.float64)
    diag = np.arange(3)
    lower[:, diag, diag] = rng.uniform(0.6, 1.4, size=(m, 3))
    upper[:, diag, diag] = rng.uniform(0.6, 1.4, size=(m, 3))
    for i in range(1, 3):
        for j in range(i):
            lower[:, i, j] = rng.uniform(-0.15, 0.15, size=m)
            upper[:, j, i] = rng.uniform(-0.15, 0.15, size=m)
    jac = np.matmul(lower, upper).transpose(1, 2, 0)
    return np.ascontiguousarray(jac, dtype=dtype)


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    if not isinstance(shape, (tuple, list)) or len(shape) != 1:
        raise ValueError('expected one spatial dimension (M,)')
    m = shape[0]
    if type(m) is not int or m < 1:
        raise ValueError('expected a positive integer element count')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype: ' + dtype.name)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be a nonnegative 32-bit integer')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict or None')
    p = dict(PARAMS)
    if params:
        if set(params) - set(PARAMS):
            raise ValueError('unknown parameters')
        p.update(params)
    rng = np.random.default_rng(seed)
    n_global = max(6, m)
    e_idx = np.arange(6, dtype=np.int64)[:, None]
    n_idx = np.arange(m, dtype=np.int64)[None, :]
    dofs = np.ascontiguousarray((n_idx + e_idx) % n_global, dtype=np.int64)
    a = rng.uniform(-1.0, 1.0, size=n_global).astype(dtype)
    jac = _positive_jacobian(m, dtype, rng)
    arrays = {'a': a, 'dofs': dofs, 'jacobian': jac}
    name = str((m,)) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, p)
