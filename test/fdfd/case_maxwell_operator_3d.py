"""Deterministic workload cases for fdfd.maxwell_operator_3d."""
import numpy as np

CASES = [(32, 32, 32), (64, 64, 64), (128, 128, 128)]
DTYPES = ("complex64", "complex128")
PARAMS = {'spacing': [0.7, 1.1, 0.9], 'omega': 0.8}
SMALL = [(1, 1, 1), (1, 2, 3), (2, 3, 5)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    shape = tuple(int(v) for v in shape)
    if len(shape) != 3 or any(v < 1 for v in shape):
        raise ValueError("expected three positive spatial dimensions")
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError("unsupported dtype")
    if params is not None and not isinstance(params, dict):
        raise TypeError("params must be a dict")
    merged = dict(PARAMS)
    if params is not None:
        merged.update(params)
    if not isinstance(merged.get("spacing"), (tuple, list)) or len(merged["spacing"]) != 3:
        raise ValueError("spacing must contain three values")
    host = dict(merged)
    host["spacing"] = [float(v) for v in merged["spacing"]]
    if "omega" in host:
        host["omega"] = float(host["omega"])
    rng = np.random.default_rng(seed)
    real = np.float32 if dtype == np.dtype("complex64") else np.float64
    field = (rng.standard_normal((3, *shape)) + 1j * rng.standard_normal((3, *shape))).astype(dtype)
    field = np.ascontiguousarray(field, dtype=dtype)
    epsilon = np.ascontiguousarray(rng.uniform(1.0, 4.0, size=shape), dtype=real)
    sigma = np.ascontiguousarray(rng.uniform(0.0, 0.5, size=shape), dtype=real)
    mu_inv = np.ascontiguousarray(rng.uniform(0.5, 1.5, size=shape), dtype=real)
    arrays = {"field": field, "epsilon": epsilon, "sigma": sigma, "mu_inv": mu_inv}
    name = str(shape) + "/" + dtype.name + "/seed=" + str(seed)
    return Case(name, arrays, host)
