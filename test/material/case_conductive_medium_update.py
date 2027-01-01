"""Deterministic material workload inputs for material.conductive_medium_update."""
import numpy as np


CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1, 1, 1), (3, 1, 5), (17, 19, 23)]


def _uniform(rng, shape, dtype, low, high):
    values = rng.random(shape, dtype=dtype)
    values *= dtype.type(high - low)
    values += dtype.type(low)
    return values


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    shape = tuple(int(v) for v in shape)
    if len(shape) != 3 or any(v <= 0 for v in shape):
        raise ValueError('three positive spatial dimensions required')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    p = dict(PARAMS)
    if params is not None:
        if not isinstance(params, dict) or set(params) - set(PARAMS):
            raise ValueError('unknown physical parameter')
        p.update(params)
    rng = np.random.default_rng(seed)
    e = _uniform(rng, (3, *shape), dtype, -1.0, 1.0)
    sigma = _uniform(rng, shape, dtype, 0.0, 0.5)
    arrays = {'e': e, 'sigma': sigma}
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, p)
