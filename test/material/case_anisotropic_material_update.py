"""Deterministic material workload inputs for material.anisotropic_material_update."""
import numpy as np


CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ('float32', 'float64')
PARAMS = {'eps0': 8.8541878128e-12}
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
    if 'eps0' in p:
        eps0 = float(p['eps0'])
        if not np.isfinite(eps0) or eps0 <= 0:
            raise ValueError('eps0 must be positive and finite')
        p['eps0'] = eps0
    rng = np.random.default_rng(seed)
    e = _uniform(rng, (3, *shape), dtype, -1.0, 1.0)
    eps_tensor = _uniform(rng, (6, *shape), dtype, -0.25, 0.25)
    eps_tensor[:3] = _uniform(rng, (3, *shape), dtype, 2.0, 4.0)
    arrays = {'e': e, 'eps_tensor': eps_tensor}
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, p)
