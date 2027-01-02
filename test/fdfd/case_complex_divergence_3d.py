"""Deterministic workload cases for fdfd.complex_divergence_3d."""
import numpy as np

OP = 'fdfd.complex_divergence_3d'
CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ('complex64', 'complex128')
PARAMS = {'spacing': [0.7, 1.1, 0.9]}
SMALL = [(1, 1, 1), (1, 2, 3), (17, 19, 23)]


def _complex_field(rng, shape, dtype):
    re = rng.standard_normal(shape)
    im = rng.standard_normal(shape)
    return np.ascontiguousarray(re + 1j * im, dtype=dtype)


def _make_arrays(shape, dt, rng):
    flux = _complex_field(rng, (3, *shape), dt)
    return {'flux': flux}


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    shape = tuple(int(n) for n in shape)
    if len(shape) != 3 or any(n < 1 for n in shape):
        raise ValueError('expected three positive spatial dimensions')
    dt = np.dtype(dtype)
    if dt.name not in DTYPES:
        raise ValueError('unsupported dtype')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict')
    merged = dict(PARAMS)
    if params is not None:
        merged.update(params)
    merged['spacing'] = [float(v) for v in merged['spacing']]
    if 'omega' in merged:
        merged['omega'] = float(merged['omega'])
    rng = np.random.default_rng(seed)
    arrays = _make_arrays(shape, dt, rng)
    name = str(shape) + '/' + dt.name + '/seed=' + str(seed)
    return Case(name, arrays, merged)
