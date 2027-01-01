"""Dense complex conjugate transpose B = A^H, tiled CUDA kernel."""
import numpy as np

from .._basic import _kernel, _registration

OP = "linalg.complex_conjugate_transpose"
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


def complex_conjugate_transpose(A, *, backend=None, implementation="default"):
    backend, xp = _backend(backend, A)
    A = _array(xp, backend, A, "A", 2)
    m, n = A.shape
    key, threads = _resolve(backend, implementation)
    if backend == "numpy":
        out = np.empty((n, m), dtype=A.dtype)
        np.conjugate(A.T, out=out)
        return out
    grid_x = (n + 31) // 32
    grid_y = (m + 31) // 32
    if grid_x > 2**31 - 1 or grid_y > 65535:
        raise ValueError("launch too large")
    out = xp.empty((n, m), dtype=A.dtype)
    precision = "float" if A.dtype == np.complex64 else "double"
    kernel = _kernel("linalg", "complex_conjugate_transpose", precision, "")
    kernel((grid_x, grid_y), (32, 8), (A, out, np.int64(m), np.int64(n)))
    return out
