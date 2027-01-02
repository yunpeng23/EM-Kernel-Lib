"""Deterministic workload cases for postprocess.surface_power_flux."""
import numpy as np

CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (17,), (257,)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(int(n) for n in shape)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected shape (M,) with M >= 1')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict')
    merged = dict(PARAMS)
    merged.update(params or {})
    m = shape[0]
    rng = np.random.default_rng(seed)
    n64 = rng.standard_normal((3, m))
    n64 /= np.sqrt(np.sum(n64 * n64, axis=0, keepdims=True))
    w64 = rng.uniform(0.1, 1.0, m)
    ef = rng.standard_normal((3, m)) + 1j * rng.standard_normal((3, m))
    hf = rng.standard_normal((3, m)) + 1j * rng.standard_normal((3, m))
    e = np.empty((2, 3, m), dtype=dtype)
    h = np.empty((2, 3, m), dtype=dtype)
    e[0] = ef.real
    e[1] = ef.imag
    h[0] = hf.real
    h[1] = hf.imag
    arrays = {
        'e': np.ascontiguousarray(e, dtype=dtype),
        'h': np.ascontiguousarray(h, dtype=dtype),
        'normal': np.ascontiguousarray(n64, dtype=dtype),
        'weight': np.ascontiguousarray(w64, dtype=dtype),
    }
    return Case(str(shape) + '/' + dtype.name + '/seed=' + str(seed), arrays, merged)
