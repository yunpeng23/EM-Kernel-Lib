"""Deterministic workload cases for fdfd.fdfd_pml_stretching_3d."""
import numpy as np

OPERATOR = 'fdfd.fdfd_pml_stretching_3d'
CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ('complex64', 'complex128')
PARAMS = {'omega': 0.8, 'eps0': 1.0}
SMALL = [(1, 1, 1), (1, 2, 3), (17, 19, 23)]


def _complex(rng, shape, dtype):
    value = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(value, dtype=dtype)


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case

    shape = tuple(int(n) for n in shape)
    if len(shape) != 3 or any(n < 1 for n in shape):
        raise ValueError('expected three positive spatial dimensions')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict')
    host = dict(PARAMS)
    if params is not None:
        host.update(params)
    real = np.float32 if dtype.name == 'complex64' else np.float64
    rng = np.random.default_rng(seed)
    arrays = {
        'field': _complex(rng, (3, *shape), dtype),
        'sigma_pml': np.ascontiguousarray(rng.uniform(0.0, 2.0, (3, *shape)), dtype=real),
        'kappa': np.ascontiguousarray(rng.uniform(1.0, 2.0, (3, *shape)), dtype=real),
    }
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, host)
