"""Elementwise complex axpy z = alpha * x + y, new output array."""
import math
import numpy as np

from .._basic import _kernel, _registration

OP = "linalg.complex_axpy"
_COMPLEX = (np.dtype("complex64"), np.dtype("complex128"))
_DEFAULTS = {"cuda": "cuda_b256", "numpy": "numpy_roll"}
_BLOCKS = {"cuda_b256": (256, 1, "")}
_BLOCKS["cuda_opt08"] = (256, 1, "")
_FALLBACK = {
    "cuda": {"cuda_b256": "256 threads per block"},
    "numpy": {"numpy_roll": "vectorized NumPy"},
}


def _resolve(backend, implementation):
    reg = None
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        pass
    defaults = reg.defaults if reg is not None else _DEFAULTS
    blocks = getattr(reg, "blocks", _BLOCKS) if reg is not None else _BLOCKS
    key = defaults[backend] if implementation == "default" else implementation
    if not isinstance(key, str):
        raise ValueError("unknown implementation")
    if backend == "cuda" and key in blocks and key != "numpy_roll":
        block = blocks[key]
    else:
        options = reg.implementations(backend) if reg is not None else _FALLBACK.get(backend, {})
        if key not in options:
            raise ValueError("unknown implementation")
        block = blocks.get(key, 256) if isinstance(blocks, dict) else 256
    threads = int(block[0]) if isinstance(block, (tuple, list)) else int(block)
    items = int(block[1]) if isinstance(block, (tuple, list)) and len(block) > 1 else 1
    if items < 1:
        items = 1
    return key, threads, items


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
    if backend == "cuda" and value.device.id != xp.cuda.runtime.getDevice():
        raise ValueError("wrong CUDA device")
    return value


def _alpha(value, real):
    t = type(value)
    if t is complex or t is float or t is int:
        try:
            if t is complex:
                re_v = real(value.real)
                im_v = real(value.imag)
            else:
                re_v = real(value)
                im_v = real(0.0)
        except (OverflowError, ValueError, TypeError):
            raise ValueError("invalid alpha")
        if math.isfinite(re_v) and math.isfinite(im_v):
            return re_v, im_v
        raise ValueError("invalid alpha")
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, complex, np.integer, np.floating, np.complexfloating)):
        raise TypeError("finite real or complex scalar alpha required")
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            re_v = real(np.real(value))
            im_v = real(np.imag(value))
    except (OverflowError, ValueError, TypeError):
        raise ValueError("invalid alpha")
    if not (np.isfinite(re_v) and np.isfinite(im_v)):
        raise ValueError("invalid alpha")
    return re_v, im_v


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
    key, threads, items = _resolve(backend, implementation)
    if backend == "numpy":
        scalar = x.dtype.type(complex(float(alpha_re), float(alpha_im)))
        out = np.empty(x.shape, dtype=x.dtype)
        np.multiply(x, scalar, out=out)
        np.add(out, y, out=out)
        return out
    n = x.shape[0]
    blocks = (n + threads * items - 1) // (threads * items)
    if blocks > 2**31 - 1:
        raise ValueError("launch too large")
    out = xp.empty(x.shape, dtype=x.dtype)
    precision = "float" if x.dtype == np.complex64 else "double"
    kernel = _kernel("linalg", "complex_axpy", precision, "")
    kernel((blocks,), (threads,), (x, y, out, np.int64(n), alpha_re, alpha_im))
    return out

# candidate cuda_opt08 items-aware launch (256, 1)
