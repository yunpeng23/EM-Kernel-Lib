"""Three-dimensional frequency-domain PML inverse stretching F_a/s_a with s_a=kappa_a-i*sigma_pml_a/(omega*eps0). field/sigma_pml/kappa (3,nx,ny,nz). CUDA cuda_b256, NumPy numpy_roll."""
from numbers import Real

import numpy as np

from .._basic import _kernel, _registration

NAME = 'fdfd_pml_stretching_3d'
OP = 'fdfd.' + NAME
_ARRAY_KEYS = ('field', 'sigma_pml', 'kappa')
_PARAM_KEYS = ('omega', 'eps0')
_COMPLEX = (np.dtype('complex64'), np.dtype('complex128'))
_DEFAULTS = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
_FALLBACK = {
    'cuda': {'cuda_b256': '256 threads per block'},
    'numpy': {'numpy_roll': 'vectorized NumPy'},
}


def _resolve(backend, implementation, first):
    if backend is None:
        if isinstance(first, np.ndarray):
            backend = 'numpy'
        elif hasattr(first, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected NumPy or CUDA arrays')
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        reg = None
    if reg is None:
        defaults = _DEFAULTS
        options = _FALLBACK[backend]
        blocks = {'cuda_b256': (256, 1, '')}
    else:
        defaults = reg.defaults
        options = reg.implementations(backend)
        blocks = getattr(reg, 'blocks', {})
    key = defaults[backend] if implementation == 'default' else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError('unknown implementation')
    block = blocks.get(key, (256, 1, '')) if isinstance(blocks, dict) else (256, 1, '')
    if isinstance(block, dict):
        block = block.get('threads', block.get('block', 256))
    elif isinstance(block, (tuple, list)):
        block = block[0]
    threads = int(block)
    if threads <= 0:
        raise ValueError('invalid block size')
    if backend == 'cuda':
        import cupy as xp
        device = xp.cuda.Device().id
    else:
        xp = np
        device = None
    return backend, xp, device, threads


def _array(xp, backend, device, value, name, dtype, shape):
    if not isinstance(value, xp.ndarray):
        raise TypeError(name + ' must be an array on the selected backend')
    if value.dtype != dtype:
        raise TypeError(name + ' has invalid dtype')
    if value.shape != shape or value.ndim != 4:
        raise ValueError(name + ' has invalid shape')
    if not value.flags.c_contiguous:
        raise ValueError(name + ' must be C contiguous')
    ptr = value.ctypes.data if xp is np else value.data.ptr
    if ptr % value.itemsize:
        raise ValueError(name + ' must be naturally aligned')
    if backend == 'cuda' and value.device.id != device:
        raise ValueError(name + ' must be on the current CUDA device')
    return value


def _positive(name, value, real):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(name + ' must be a real host scalar')
    try:
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            number = real.type(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(name + ' is outside real precision') from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(name + ' must be positive and finite in real precision')
    return number


def _numpy(field, sigma_pml, kappa, omega, eps0):
    we = omega * eps0
    ratio = sigma_pml / we
    s = np.empty(field.shape, dtype=field.dtype)
    s.real = kappa
    s.imag = -ratio
    out = np.empty(field.shape, dtype=field.dtype)
    np.divide(field, s, out=out)
    return out


def fdfd_pml_stretching_3d(field, sigma_pml, kappa, omega, eps0, *, backend=None, implementation='default'):
    """Apply the pointwise 3D frequency-domain operator; returns a new array."""
    backend, xp, device, threads = _resolve(backend, implementation, field)
    if not isinstance(field, xp.ndarray) or field.dtype not in _COMPLEX:
        raise TypeError('field must be complex64 or complex128')
    if field.ndim != 4 or field.shape[0] != 3 or any(
            int(d) < 1 for d in field.shape[1:]):
        raise ValueError('expected shape (3, nx, ny, nz) with positive dimensions')
    dims = tuple(int(d) for d in field.shape[1:])
    real = np.dtype('float32') if field.dtype == np.dtype('complex64') else np.dtype('float64')
    _array(xp, backend, device, field, 'field', field.dtype, (3, *dims))
    _array(xp, backend, device, sigma_pml, 'sigma_pml', real, (3, *dims))
    _array(xp, backend, device, kappa, 'kappa', real, (3, *dims))
    omega = _positive('omega', omega, real)
    eps0 = _positive('eps0', eps0, real)
    if backend == 'numpy':
        return _numpy(field, sigma_pml, kappa, omega, eps0)
    out = xp.empty(field.shape, dtype=field.dtype)
    count = dims[0] * dims[1] * dims[2]
    blocks = (count + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError('launch too large')
    precision = 'float' if field.dtype == np.dtype('complex64') else 'double'
    kernel = _kernel('fdfd', NAME, precision, '')
    kernel((blocks,), (threads,), (field, sigma_pml, kappa, out, np.int64(count), omega, eps0))
    return out
