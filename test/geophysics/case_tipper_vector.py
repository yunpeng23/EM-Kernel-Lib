"""Deterministic workload cases for geophysics.tipper_vector."""
import numpy as np

OPERATOR = 'geophysics.tipper_vector'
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
    # Polarization 0 mostly x-directed, polarization 1 mostly y-directed;
    # off-diagonal cross-polarization terms <= 0.25 bound |D| away from zero.
    hx0 = (1.0 + rng.uniform(-0.25, 0.25, n)) + 1j * rng.uniform(-0.25, 0.25, n)
    hy1 = (1.0 + rng.uniform(-0.25, 0.25, n)) + 1j * rng.uniform(-0.25, 0.25, n)
    hy0 = rng.uniform(-0.25, 0.25, n) + 1j * rng.uniform(-0.25, 0.25, n)
    hx1 = rng.uniform(-0.25, 0.25, n) + 1j * rng.uniform(-0.25, 0.25, n)
    tzx = rng.uniform(-0.5, 0.5, n) + 1j * rng.uniform(-0.5, 0.5, n)
    tzy = rng.uniform(-0.5, 0.5, n) + 1j * rng.uniform(-0.5, 0.5, n)
    amp = rng.uniform(0.5, 2.0, n)
    hx0, hy0, hx1, hy1 = hx0 * amp, hy0 * amp, hx1 * amp, hy1 * amp
    hz0 = tzx * hx0 + tzy * hy0
    hz1 = tzx * hx1 + tzy * hy1
    h_horizontal = np.empty((2, 2, 2, n), dtype=dtype)
    h_horizontal[0, 0, 0] = hx0.real
    h_horizontal[1, 0, 0] = hx0.imag
    h_horizontal[0, 0, 1] = hy0.real
    h_horizontal[1, 0, 1] = hy0.imag
    h_horizontal[0, 1, 0] = hx1.real
    h_horizontal[1, 1, 0] = hx1.imag
    h_horizontal[0, 1, 1] = hy1.real
    h_horizontal[1, 1, 1] = hy1.imag
    h_vertical = np.empty((2, 2, n), dtype=dtype)
    h_vertical[0, 0] = hz0.real
    h_vertical[1, 0] = hz0.imag
    h_vertical[0, 1] = hz1.real
    h_vertical[1, 1] = hz1.imag
    arrays = {'h_horizontal': h_horizontal, 'h_vertical': h_vertical}

    return Case(f'{shape}/{dtype.name}/seed={seed}', arrays, merged)
