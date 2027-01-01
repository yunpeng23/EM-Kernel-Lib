"""Elementwise complex diagonal solve y = x / diagonal."""
import numpy as np

from .._basic import _kernel, _registration

OP = "linalg.diagonal_preconditioner"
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


def diagonal_preconditioner(diagonal, x, *, backend=None, implementation="default"):
    backend, xp = _backend(backend, diagonal)
    diagonal = _array(xp, backend, diagonal, "diagonal", 1)
    x = _array(xp, backend, x, "x", 1)
    if x.dtype != diagonal.dtype:
        raise TypeError("diagonal and x must share precision")
    if x.shape != diagonal.shape:
        raise ValueError("diagonal and x must have the same shape")
    key, threads = _resolve(backend, implementation)
    if backend == "numpy":
        out = np.empty(x.shape, dtype=x.dtype)
        np.divide(x, diagonal, out=out)
        return out
    n = x.shape[0]
    blocks = (n + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError("launch too large")
    out = xp.empty(x.shape, dtype=x.dtype)
    precision = "float" if x.dtype == np.complex64 else "double"
    kernel = _kernel("linalg", "diagonal_preconditioner", precision, "")
    kernel((blocks,), (threads,), (diagonal, x, out, np.int64(n)))
    return out
