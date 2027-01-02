"""Deterministic unique-DOF workload cases for fem.fem_boundary_constraint."""
import numpy as np

CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (7,), (257,)]


def _count(value):
    if type(value) is not int or value < 1:
        raise ValueError('expected a positive integer DOF count')
    return value


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    if not isinstance(shape, (tuple, list)) or len(shape) != 1:
        raise ValueError('expected one spatial dimension (N,)')
    n = _count(shape[0])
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
    k = n // 16 if n >= 16 else n // 2
    x = rng.uniform(-1.0, 1.0, size=n).astype(dtype)
    if k:
        dofs = np.ascontiguousarray(rng.choice(n, size=k, replace=False), dtype=np.int64)
        vals = rng.uniform(-1.0, 1.0, size=k).astype(dtype)
        vals[::4] = 0
        values = np.ascontiguousarray(vals, dtype=dtype)
    else:
        dofs = np.empty(0, dtype=np.int64)
        values = np.empty(0, dtype=dtype)
    arrays = {'x': x, 'constrained_dofs': dofs, 'values': values}
    name = str((n,)) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, p)
