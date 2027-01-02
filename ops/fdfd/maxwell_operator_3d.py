"""Frequency-domain Maxwell operator A(E) = curl-curl + (-w^2 eps + i w sigma) E."""
from numbers import Real

import numpy as np

from .._basic import _kernel, _registration

OP = "fdfd.maxwell_operator_3d"
_COMPLEX = (np.dtype("complex64"), np.dtype("complex128"))
_DEFAULTS = {"cuda": "cuda_b256", "numpy": "numpy_roll"}
_BLOCKS = {"cuda_b256": (256, 1, "")}
_FALLBACK = {
    "cuda": {"cuda_b256": "256 threads per block"},
    "numpy": {"numpy_roll": "vectorized NumPy"},
}


def _backend(backend, first):
    if backend is None:
        backend = "numpy" if isinstance(first, np.ndarray) else "cuda"
    if backend == "cuda":
        import cupy as xp
    elif backend == "numpy":
        xp = np
    else:
        raise ValueError("unknown backend")
    return backend, xp


def _check_layout(xp, backend, value):
    if not value.flags.c_contiguous:
        raise ValueError("array must be C contiguous")
    pointer = value.ctypes.data if xp is np else value.data.ptr
    if pointer % value.itemsize:
        raise ValueError("array must be naturally aligned")
    if backend == "cuda" and value.device.id != xp.cuda.Device().id:
        raise ValueError("array is on a different CUDA device")


def _complex_field(xp, backend, field):
    if not isinstance(field, xp.ndarray):
        raise TypeError("field must be an array on the selected backend")
    if field.dtype not in _COMPLEX:
        raise TypeError("field must be complex64 or complex128")
    if field.ndim != 4 or field.shape[0] != 3 or any(s < 1 for s in field.shape[1:]):
        raise ValueError("field must have shape (3, nx, ny, nz) with positive spatial sizes")
    _check_layout(xp, backend, field)
    return field


def _real_material(xp, backend, value, dims, real_dtype, name):
    if not isinstance(value, xp.ndarray):
        raise TypeError(name + " must be an array on the selected backend")
    if value.dtype != real_dtype:
        raise TypeError(name + " must match field real precision")
    if value.ndim != 3 or value.shape != dims or any(s < 1 for s in value.shape):
        raise ValueError(name + " must have the spatial shape of field")
    _check_layout(xp, backend, value)
    return value


def _host_real(value, real_dtype, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(name + " must be a real host scalar")
    try:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            number = real_dtype(value)
    except (OverflowError, ValueError, TypeError):
        raise ValueError("invalid " + name)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(name + " must be positive and finite at field precision")
    return number


def _spacing(spacing, real_dtype):
    if not isinstance(spacing, (tuple, list, np.ndarray)) or np.ndim(spacing) != 1 or len(spacing) != 3:
        raise ValueError("spacing must be a sequence of three positive reals")
    return tuple(_host_real(v, real_dtype, "spacing") for v in spacing)


def _resolve(backend, implementation):
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        defaults = _DEFAULTS
        options = _FALLBACK[backend]
        blocks = _BLOCKS
    else:
        defaults = reg.defaults
        options = reg.implementations(backend)
        blocks = getattr(reg, "blocks", _BLOCKS)
    key = defaults[backend] if implementation == "default" else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError("unknown implementation")
    block = blocks.get(key, 256)
    if isinstance(block, (tuple, list)):
        threads = int(block[0])
        variant = block[2] if len(block) > 2 else ""
    else:
        threads = int(block)
        variant = ""
    if threads < 1 or variant is None:
        raise ValueError("invalid implementation block configuration")
    return key, threads, str(variant)


def _numpy(field, epsilon, sigma, mu_inv, dx, dy, dz, omega):
    h = (dx, dy, dz)
    g = []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        ce = ((np.roll(field[c], -1, axis=b) - field[c]) / h[b]
              - (np.roll(field[b], -1, axis=c) - field[b]) / h[c])
        g.append(mu_inv * ce)
    mr = -(omega * omega) * epsilon
    mi = omega * sigma
    out = np.empty(field.shape, dtype=field.dtype)
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        k = ((g[c] - np.roll(g[c], 1, axis=b)) / h[b]
             - (g[b] - np.roll(g[b], 1, axis=c)) / h[c])
        out[a].real = k.real + (mr * field[a].real - mi * field[a].imag)
        out[a].imag = k.imag + (mr * field[a].imag + mi * field[a].real)
    return out


def maxwell_operator_3d(field, epsilon, sigma, mu_inv, spacing, omega, *, backend=None, implementation="default"):
    backend, xp = _backend(backend, field)
    field = _complex_field(xp, backend, field)
    dims = field.shape[1:]
    real_dtype = np.float32 if field.dtype == np.complex64 else np.float64
    epsilon = _real_material(xp, backend, epsilon, dims, real_dtype, "epsilon")
    sigma = _real_material(xp, backend, sigma, dims, real_dtype, "sigma")
    mu_inv = _real_material(xp, backend, mu_inv, dims, real_dtype, "mu_inv")
    dx, dy, dz = _spacing(spacing, real_dtype)
    om = _host_real(omega, real_dtype, "omega")
    key, threads, variant = _resolve(backend, implementation)
    if backend == "numpy":
        return _numpy(field, epsilon, sigma, mu_inv, dx, dy, dz, om)
    nx, ny, nz = (int(d) for d in dims)
    n = nx * ny * nz
    blocks = (n + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError("launch too large")
    out = xp.empty(field.shape, dtype=field.dtype)
    precision = "float" if field.dtype == np.complex64 else "double"
    kernel = _kernel("fdfd", "maxwell_operator_3d", precision, variant)
    kernel((blocks,), (threads,), (field, epsilon, sigma, mu_inv, out,
                                  np.int64(nx), np.int64(ny), np.int64(nz), dx, dy, dz, om))
    return out
