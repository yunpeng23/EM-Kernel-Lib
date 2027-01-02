"""Deterministic workload cases for postprocess.radar_cross_section."""
import numpy as np

CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {'e_inc': 2.0}
SMALL = [(1,), (17,), (257,)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    shape = tuple(int(n) for n in shape)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected a one-dimensional positive shape (K,)')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    merged = dict(PARAMS)
    if params is not None:
        if not isinstance(params, dict):
            raise TypeError('params must be a dict')
        merged.update(params)
    merged = {key: float(value) for key, value in merged.items()}

    k_count = shape[0]
    rng = np.random.default_rng(seed)
    real = rng.standard_normal((2, k_count))
    imag = rng.standard_normal((2, k_count))
    e_inf = np.ascontiguousarray(np.stack((real, imag), axis=0).astype(dtype, copy=False))
    arrays = {'e_inf': e_inf}
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, merged)
