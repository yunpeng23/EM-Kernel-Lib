"""Deterministic workload cases for material.debye_polarization_update."""
import numpy as np


OPERATOR = 'material.debye_polarization_update'
CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ('float32', 'float64')
PARAMS = {'dt': 1.0e-12, 'eps0': 8.8541878128e-12}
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
    state = (rng.uniform(-1.0, 1.0, (3, *shape)) * 1.0e-12).astype(dtype)
    e = rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype)
    tau = rng.uniform(1.0e-11, 1.0e-10, shape).astype(dtype)
    delta_eps = rng.uniform(0.0, 4.0, shape).astype(dtype)
    arrays = {'state': state, 'e': e, 'tau': tau, 'delta_eps': delta_eps}
    return Case(str(shape) + '/' + dtype.name + '/seed=' + str(seed),
                arrays, merged)
