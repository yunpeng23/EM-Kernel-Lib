"""Workload shapes and input generator for linalg.complex_dot_product."""
import numpy as np


CASES = [(65536,), (1048576,), (4194304,)]
DTYPES = ('complex64', 'complex128')
PARAMS = {}
SMALL = [(1,), (17,), (257,)]


def make(shape, dtype, seed, params):
    from emkernels.workloads import Case
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(int(n) for n in shape)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected a nonempty 1D shape')
    p = dict(PARAMS)
    p.update(params or {})
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    y = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)
    arrays = {'x': x, 'y': y}
    return Case(str(shape) + '/' + dtype.name + '/seed=' + str(seed), arrays, p)
