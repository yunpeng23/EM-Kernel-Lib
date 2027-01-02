"""Deterministic workload cases for postprocess.field_magnitude_phase."""
import numpy as np

OP = 'postprocess.field_magnitude_phase'
CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1, 1, 1), (1, 2, 3), (17, 19, 23)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    shape = tuple(int(n) for n in shape)
    if len(shape) != 3 or any(n < 1 for n in shape):
        raise ValueError('expected three positive spatial dimensions')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict or None')
    merged = dict(PARAMS)
    if params is not None:
        merged.update(params)
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1.0, 1.0, (2, *shape)).astype(dtype)
    arrays = {'u': u}
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, merged)
