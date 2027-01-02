"""Hermitian adjoint of the 3D FDFD Maxwell operator (real materials)."""
from numbers import Real

import numpy as np

from .._basic import _kernel, _registration

OP = 'fdfd.fdfd_adjoint_operator_3d'
NAME = 'fdfd_adjoint_operator_3d'

def _threads(reg, key):
    blocks = getattr(reg, 'blocks', None) or {}
    block = blocks.get(key, 256)
    if isinstance(block, dict):
        block = block.get('threads', block.get('block', 256))
    elif isinstance(block, (tuple, list)):
        block = block[0] if block else 256
    threads = int(block)
    if threads <= 0:
        raise ValueError('invalid block size')
    return threads


def _resolve(first, backend, implementation):
    if backend is None:
        if isinstance(first, np.ndarray):
            backend = 'numpy'
        elif hasattr(first, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected NumPy or CuPy arrays')
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    reg = _registration(OP)
    options = reg.implementations(backend)
    key = reg.defaults[backend] if implementation == 'default' else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError('unknown implementation')
    if backend == 'cuda':
        import cupy as xp
        device = xp.cuda.Device().id
    else:
        xp = np
        device = None
    return backend, key, xp, device, _threads(reg, key)


def _check_array(a, xp, dtype, shape, device):
    if not isinstance(a, xp.ndarray):
        raise TypeError('array on the selected backend required')
    if a.dtype != dtype:
        raise TypeError('unexpected array dtype')
    if tuple(a.shape) != tuple(shape) or not a.flags.c_contiguous:
        raise ValueError('unexpected array shape or layout')
    ptr = a.ctypes.data if xp is np else a.data.ptr
    if ptr % a.itemsize:
        raise ValueError('unaligned array')
    if xp is not np and a.device.id != device:
        raise ValueError('wrong CUDA device')


def _vector_meta(a, xp, device):
    if not isinstance(a, xp.ndarray):
        raise TypeError('vector field on the selected backend required')
    if a.dtype not in (np.dtype('complex64'), np.dtype('complex128')):
        raise TypeError('expected complex64 or complex128 field')
    if a.ndim != 4 or a.shape[0] != 3 or any(int(s) < 1 for s in a.shape[1:]):
        raise ValueError('expected shape (3,nx,ny,nz) with positive sizes')
    dims = tuple(int(s) for s in a.shape[1:])
    _check_array(a, xp, a.dtype, (3,) + dims, device)
    real = np.dtype('float32') if a.dtype == np.dtype('complex64') else np.dtype('float64')
    return dims, a.dtype, real


def _host_scalar(value, real, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(name + ' must be a real host scalar')
    try:
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            number = real.type(value)
    except (OverflowError, ValueError, TypeError):
        raise ValueError('invalid ' + name)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(name + ' must be positive and finite at field precision')
    return number


def _spacing(spacing, real):
    if (not isinstance(spacing, (tuple, list, np.ndarray))
            or np.ndim(spacing) != 1 or len(spacing) != 3):
        raise ValueError('spacing must be a length-3 sequence')
    return tuple(_host_scalar(v, real, 'spacing') for v in spacing)


def _precision_and_inv(h_vals, real):
    dtype = real.type
    inv = tuple(dtype(dtype(1.0) / v) for v in h_vals)
    precision = 'float' if real == np.dtype('float32') else 'double'
    return precision, inv


def _launch_blocks(count, threads):
    grid = (count + threads - 1) // threads
    if grid < 1 or grid > 2**31 - 1:
        raise ValueError('launch too large')
    return grid



def _numpy_adjoint(field, epsilon, sigma, mu_inv, h_vals, omega_v):
    real = np.dtype('float32') if field.dtype == np.complex64 else np.dtype('float64')
    ix, iy, iz = (real.type(1.0) / v for v in h_vals)
    e0, e1, e2 = field[0], field[1], field[2]
    ce = np.empty_like(field)
    ce[0] = (np.roll(e2, -1, axis=1) - e2) * iy - (np.roll(e1, -1, axis=2) - e1) * iz
    ce[1] = (np.roll(e0, -1, axis=2) - e0) * iz - (np.roll(e2, -1, axis=0) - e2) * ix
    ce[2] = (np.roll(e1, -1, axis=0) - e1) * ix - (np.roll(e0, -1, axis=1) - e0) * iy
    w = ce * mu_inv[None, ...]
    w0, w1, w2 = w[0], w[1], w[2]
    out = np.empty_like(field)
    out[0] = (w2 - np.roll(w2, 1, axis=1)) * iy - (w1 - np.roll(w1, 1, axis=2)) * iz
    out[1] = (w0 - np.roll(w0, 1, axis=2)) * iz - (w2 - np.roll(w2, 1, axis=0)) * ix
    out[2] = (w1 - np.roll(w1, 1, axis=0)) * ix - (w0 - np.roll(w0, 1, axis=1)) * iy
    mass_re = -(omega_v * omega_v) * epsilon
    mass_im = -(omega_v) * sigma
    mass = (mass_re + 1j * mass_im).astype(field.dtype, copy=False)
    out += mass[None, ...] * field
    return out


def fdfd_adjoint_operator_3d(field, epsilon, sigma, mu_inv, spacing, omega, *, backend=None, implementation='default'):
    """Return C^dag (mu_inv * C E) + (-omega^2 eps - i omega sigma) E."""
    backend, key, xp, device, threads = _resolve(field, backend, implementation)
    dims, dtype, real = _vector_meta(field, xp, device)
    for mat in (epsilon, sigma, mu_inv):
        _check_array(mat, xp, real, dims, device)
    h_vals = _spacing(spacing, real)
    omega_v = _host_scalar(omega, real, 'omega')
    precision, inv = _precision_and_inv(h_vals, real)
    if backend == 'numpy':
        return _numpy_adjoint(field, epsilon, sigma, mu_inv, h_vals, omega_v)
    nx, ny, nz = dims
    grid = _launch_blocks(nx * ny * nz, threads)
    out = xp.empty(field.shape, dtype=dtype)
    kernel = _kernel('fdfd', NAME, precision, '')
    kernel((grid,), (threads,), (
        field, epsilon, sigma, mu_inv, out,
        np.int64(nx), np.int64(ny), np.int64(nz), *inv, omega_v))
    return out
