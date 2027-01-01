"""Deterministic workload constructor for linalg.diagonal_preconditioner."""
import numpy as np


CASES = [(4096,), (65536,), (1048576,)]
DTYPES = ("complex64", "complex128")
PARAMS = {}
SMALL = [(1,), (17,), (257,)]


def make(shape, dtype, seed, params):
    from emkernels.workloads import Case
    shape = tuple(int(v) for v in shape)
    dtype = np.dtype(dtype)
    if len(shape) != 1 or any(v < 1 for v in shape):
        raise ValueError("expected a one-dimensional positive shape")
    if dtype.name not in DTYPES:
        raise ValueError("unsupported dtype")
    host = dict(PARAMS)
    host.update(params or {})
    rng = np.random.default_rng(seed)
    radius = rng.uniform(0.5, 1.5, size=shape)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=shape)
    diagonal = (radius * np.exp(1j * phase)).astype(dtype)
    x = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    name = str(shape) + "/" + dtype.name + "/seed=" + str(seed)
    return Case(name, {"diagonal": diagonal, "x": x}, host)
