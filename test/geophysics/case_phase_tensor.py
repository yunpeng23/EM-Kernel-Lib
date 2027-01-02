"""Deterministic workload cases for geophysics.phase_tensor."""
import numpy as np

OPERATOR = 'geophysics.phase_tensor'
CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (17,), (257,)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case

    shape = tuple(int(v) for v in shape)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected spatial shape (N,) with N >= 1')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict or None')
    merged = dict(PARAMS)
    if params is not None:
        merged.update(params)
    n = shape[0]
    rng = np.random.default_rng(seed)
    # Real part X has diagonals in [1.25, 1.75] and off-diagonals in [-0.4, 0.4],
    # so det(X) >= 1.25^2 - 0.4^2 = 1.40 > 0 for every site (well-conditioned).
    x00 = 1.5 + rng.uniform(-0.25, 0.25, n)
    x11 = 1.5 + rng.uniform(-0.25, 0.25, n)
    x01 = rng.uniform(-0.4, 0.4, n)
    x10 = rng.uniform(-0.4, 0.4, n)
    y00 = rng.uniform(-1.0, 1.0, n)
    y01 = rng.uniform(-1.0, 1.0, n)
    y10 = rng.uniform(-1.0, 1.0, n)
    y11 = rng.uniform(-1.0, 1.0, n)
    scale = rng.uniform(0.5, 2.0, n)
    z = np.empty((2, 2, 2, n), dtype=dtype)
    z[0, 0, 0] = x00 * scale
    z[0, 0, 1] = x01 * scale
    z[0, 1, 0] = x10 * scale
    z[0, 1, 1] = x11 * scale
    z[1, 0, 0] = y00 * scale
    z[1, 0, 1] = y01 * scale
    z[1, 1, 0] = y10 * scale
    z[1, 1, 1] = y11 * scale
    arrays = {'z': z}

    return Case(f'{shape}/{dtype.name}/seed={seed}', arrays, merged)
