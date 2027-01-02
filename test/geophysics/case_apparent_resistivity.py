"""Deterministic workload cases for geophysics.apparent_resistivity."""
import numpy as np

OP = 'geophysics.apparent_resistivity'
CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {'omega': 2.0, 'mu': 0.5}
SMALL = [(1,), (17,), (257,)]


def make(shape, dtype, seed, params=None):
    shape = tuple(int(n) for n in shape)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected one positive spatial dimension (N,)')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    merged = dict(PARAMS)
    if params is not None:
        if not isinstance(params, dict):
            raise TypeError('params must be a dict or None')
        merged.update(params)
    merged = {'omega': float(merged['omega']), 'mu': float(merged['mu'])}
    n = shape[0]
    rng = np.random.default_rng(seed)
    z = rng.uniform(-2.0, 2.0, (2, 2, 2, n)).astype(dtype)
    # Ensure random impedance magnitudes stay comfortably away from exact zero.
    z[0, 0, 1] += dtype.type(0.25)
    z[1, 0, 1] += dtype.type(-0.25)
    z[0, 1, 0] += dtype.type(-0.25)
    z[1, 1, 0] += dtype.type(0.25)
    z = np.ascontiguousarray(z, dtype=dtype)
    arrays = {'z': z}
    from emkernels.workloads import Case
    return Case(str(shape) + '/' + dtype.name + '/seed=' + str(seed), arrays, merged)
