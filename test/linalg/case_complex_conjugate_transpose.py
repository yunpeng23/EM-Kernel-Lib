"""Deterministic workload constructor for linalg.complex_conjugate_transpose."""
import numpy as np


CASES = [(1024, 2048), (2048, 4096), (4096, 4096)]
DTYPES = ("complex64", "complex128")
PARAMS = {}
SMALL = [(3, 7), (17, 19), (1, 5)]


def make(shape, dtype, seed, params):
    from emkernels.workloads import Case
    shape = tuple(int(v) for v in shape)
    dtype = np.dtype(dtype)
    if len(shape) != 2 or any(v < 1 for v in shape):
        raise ValueError("expected a two-dimensional positive shape")
    if dtype.name not in DTYPES:
        raise ValueError("unsupported dtype")
    host = dict(PARAMS)
    host.update(params or {})
    rng = np.random.default_rng(seed)
    matrix = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    name = str(shape) + "/" + dtype.name + "/seed=" + str(seed)
    return Case(name, {"A": matrix}, host)
