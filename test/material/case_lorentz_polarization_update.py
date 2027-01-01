"""Deterministic workload cases for material.lorentz_polarization_update."""
import numpy as np


OPERATOR = 'material.lorentz_polarization_update'
CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ('float32', 'float64')
PARAMS = {'dt': 1.0e-16, 'eps0': 8.8541878128e-12}
SMALL = [(1, 1, 1), (1, 2, 3), (17, 19, 23)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    shape = tuple(int(n) for n in shape)
    if len(shape) != 3 or any(n < 1 for n in shape):
        raise ValueError('expected three positive spatial dimensions')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    merged = dict(PARAMS)
    if params is not None:
        merged.update(params)
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1.0, 1.0, (3, *shape)) * 1.0e-15
    q = rng.uniform(-8.0, 8.0, (3, *shape))
    state = np.stack((p, q), axis=0).astype(dtype)
    e = rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype)
    gamma = rng.uniform(1.0e11, 1.0e13, shape).astype(dtype)
    omega0 = rng.uniform(5.0e13, 2.0e14, shape).astype(dtype)
    delta_eps = rng.uniform(0.0, 4.0, shape).astype(dtype)
    arrays = {'state': state, 'e': e, 'gamma': gamma, 'omega0': omega0,
              'delta_eps': delta_eps}
    return Case(str(shape) + '/' + dtype.name + '/seed=' + str(seed),
                arrays, merged)
