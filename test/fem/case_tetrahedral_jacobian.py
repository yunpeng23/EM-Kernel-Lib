"""Deterministic positive-orientation tetrahedral workloads for fem.tetrahedral_jacobian."""
import numpy as np

CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (7,), (257,)]


def _shape(shape):
    if not isinstance(shape, (tuple, list)) or len(shape) != 1:
        raise ValueError('expected a rank-1 element shape')
    m = shape[0]
    if type(m) is not int or m < 1:
        raise ValueError('invalid element count')
    return (m,)


def _positive_jacobian(shape, dtype, seed):
    m = shape[0]
    rng = np.random.default_rng(seed)
    diag = rng.uniform(0.6, 1.4, (3, m))
    off = rng.uniform(-0.25, 0.25, (3, m))
    j = np.zeros((3, 3, m), dtype=np.float64)
    j[0, 0] = diag[0]
    j[1, 1] = diag[1]
    j[2, 2] = diag[2]
    j[1, 0] = off[0]
    j[2, 0] = off[1]
    j[2, 1] = off[2]
    return j.astype(dtype)


def _vertices(shape, dtype, seed):
    m = shape[0]
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(-1.0, 1.0, (3, m))
    j = _positive_jacobian(shape, np.float64, (seed + 0x9E3779B9) % (2**32))
    p = np.empty((4, 3, m), dtype=np.float64)
    p[0] = p0
    for a in range(3):
        p[a + 1] = p0 + j[:, a]
    return p.astype(dtype)



def make(shape, dtype, seed, params=None):
    shape = _shape(shape)
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype: ' + dtype.name)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be a nonnegative 32-bit integer')
    p = dict(PARAMS)
    if params:
        if not isinstance(params, dict) or set(params) - set(PARAMS):
            raise ValueError('unknown parameters')
        p.update(params)
    arrays = {'vertices': _vertices(shape, dtype, seed)}
    from emkernels.workloads import Case
    return Case(str(tuple(shape)) + '/' + dtype.name + '/seed=' + str(seed), arrays, p)
