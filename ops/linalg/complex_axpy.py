"""Elementwise complex axpy z = alpha * x + y, new output array."""
import numpy as np

from .._basic import _kernel, _registration

OP = "linalg.complex_axpy"
_COMPLEX = (np.dtype("complex64"), np.dtype("complex128"))
_DEFAULTS = {"cuda": "cuda_b256", "numpy": "numpy_roll"}
_BLOCKS = {"cuda_b256": (256, 1, "")}
_FALLBACK = {
    "cuda": {"cuda_b256": "256 threads per block"},
    "numpy": {"numpy_roll": "vectorized NumPy"},
}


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
    else:
        threads = int(block)
    return key, threads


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


def _array(xp, backend, value, name, ndim):
    if not isinstance(value, xp.ndarray):
        raise TypeError("expected " + name + " array on the selected backend")
    if value.dtype not in _COMPLEX:
        raise TypeError("expected complex64 or complex128 " + name)
    if value.ndim != ndim or any(size < 1 for size in value.shape):
        raise ValueError("invalid " + name + " shape")
    if not value.flags.c_contiguous:
        raise ValueError(name + " must be C contiguous")
    pointer = value.ctypes.data if xp is np else value.data.ptr
    if pointer % value.itemsize:
        raise ValueError("unaligned " + name)
    if backend == "cuda" and value.device.id != xp.cuda.Device().id:
        raise ValueError("wrong CUDA device")
    return value


def _alpha(value, real):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, complex, np.integer, np.floating, np.complexfloating)):
        raise TypeError("finite real or complex scalar alpha required")
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            re = real(np.real(value))
            im = real(np.imag(value))
    except (OverflowError, ValueError, TypeError):
        raise ValueError("invalid alpha")
    if not (np.isfinite(re) and np.isfinite(im)):
        raise ValueError("invalid alpha")
    return re, im


def complex_axpy(alpha, x, y, *, backend=None, implementation="default"):
    backend, xp = _backend(backend, x)
    x = _array(xp, backend, x, "x", 1)
    y = _array(xp, backend, y, "y", 1)
    if y.dtype != x.dtype:
        raise TypeError("x and y must share precision")
    if y.shape != x.shape:
        raise ValueError("x and y must have the same shape")
    real = np.float32 if x.dtype == np.complex64 else np.float64
    alpha_re, alpha_im = _alpha(alpha, real)
    key, threads = _resolve(backend, implementation)
    if backend == "numpy":
        scalar = x.dtype.type(complex(float(alpha_re), float(alpha_im)))
        out = np.empty(x.shape, dtype=x.dtype)
        np.multiply(x, scalar, out=out)
        np.add(out, y, out=out)
        return out
    n = x.shape[0]
    blocks = (n + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError("launch too large")
    out = xp.empty(x.shape, dtype=x.dtype)
    precision = "float" if x.dtype == np.complex64 else "double"
    kernel = _kernel("linalg", "complex_axpy", precision, "")
    kernel((blocks,), (threads,), (x, y, out, np.int64(n), alpha_re, alpha_im))
    return out
