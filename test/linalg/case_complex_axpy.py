"""Deterministic workload constructor for linalg.complex_axpy."""
import numpy as np


CASES = [(65536,), (1048576,), (4194304,)]
DTYPES = ("complex64", "complex128")
PARAMS = {"alpha": 0.75}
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
    x = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    y = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
    name = str(shape) + "/" + dtype.name + "/seed=" + str(seed)
    return Case(name, {"x": x, "y": y}, host)
