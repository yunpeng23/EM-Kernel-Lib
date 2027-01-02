"""Total radar cross section from spherical far-field phasors in split real planes."""
from numbers import Real

import numpy as np

from .._basic import _kernel, _registration

_REAL_DTYPES = (np.dtype('float32'), np.dtype('float64'))


def _backend_for(first, backend):
    if backend is None:
        if isinstance(first, np.ndarray):
            backend = 'numpy'
        elif hasattr(first, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected a NumPy or CUDA array')
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    if backend == 'numpy':
        return backend, np
    import cupy as cp
    return backend, cp


def _positive_scalar(name, value, real_dtype):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(name + ' must be a positive real host scalar')
    try:
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            number = np.dtype(real_dtype).type(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError(name + ' outside field precision') from exc
    if not np.isfinite(number) or number <= 0:
        raise ValueError(name + ' must be positive and finite in field precision')
    return number


def _check_array(xp, backend, value, name, dtype, shape):
    if not isinstance(value, xp.ndarray):
        raise TypeError('expected ' + name + ' on the selected backend')
    if value.dtype != dtype:
        raise TypeError('unexpected dtype for ' + name)
    if value.shape != shape or any(n < 1 for n in value.shape):
        raise ValueError('unexpected shape for ' + name)
    if not value.flags.c_contiguous:
        raise ValueError(name + ' must be C-contiguous')
    pointer = value.ctypes.data if xp is np else value.data.ptr
    if pointer % value.itemsize:
        raise ValueError('unaligned ' + name)
    if backend == 'cuda' and value.device.id != xp.cuda.Device().id:
        raise ValueError('wrong CUDA device for ' + name)
    return value


def _resolve_impl(reg, backend, implementation):
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in reg.implementations(backend):
        raise ValueError('unknown implementation for backend')
    return implementation


def _launch_spec(reg, implementation):
    entry = reg.blocks[implementation]
    if isinstance(entry, dict):
        threads = int(entry.get('threads', 256))
        variant = str(entry.get('variant', '') or '')
    elif isinstance(entry, (tuple, list)):
        threads = int(entry[0])
        variant = str(entry[2]) if len(entry) > 2 and entry[2] is not None else ''
    else:
        threads = int(entry)
        variant = ''
    if threads < 1 or threads > 1024:
        raise ValueError('invalid block size')
    return threads, variant

OP = 'postprocess.radar_cross_section'


def _numpy(e_inf, e_inc):
    t_re = e_inf[0, 0].astype(np.float64, copy=False)
    t_im = e_inf[1, 0].astype(np.float64, copy=False)
    p_re = e_inf[0, 1].astype(np.float64, copy=False)
    p_im = e_inf[1, 1].astype(np.float64, copy=False)
    theta_power = t_re * t_re + t_im * t_im
    phi_power = p_re * p_re + p_im * p_im
    inc = np.float64(e_inc)
    factor = (4.0 * np.pi) / (inc * inc)
    return np.ascontiguousarray((factor * (theta_power + phi_power)).astype(e_inf.dtype))


def radar_cross_section(e_inf, e_inc, *, backend=None, implementation='default'):
    """Return total RCS sigma (K,) real array in m^2 from E_inf (2,2,K)."""
    backend, xp = _backend_for(e_inf, backend)
    dtype = getattr(e_inf, 'dtype', None)
    if dtype not in _REAL_DTYPES:
        raise TypeError('e_inf must be float32 or float64')
    if not isinstance(e_inf, xp.ndarray):
        raise TypeError('expected e_inf on the selected backend')
    if (e_inf.ndim != 3 or e_inf.shape[0] != 2 or e_inf.shape[1] != 2
            or e_inf.shape[2] < 1):
        raise ValueError('e_inf must have shape (2,2,K) with K >= 1')
    k_count = int(e_inf.shape[2])
    real_np = np.dtype(dtype)
    _check_array(xp, backend, e_inf, 'e_inf', real_np, (2, 2, k_count))
    inc_val = _positive_scalar('e_inc', e_inc, real_np)

    reg = _registration(OP)
    impl = _resolve_impl(reg, backend, implementation)
    if backend == 'numpy':
        return _numpy(e_inf, inc_val)

    threads, variant = _launch_spec(reg, impl)
    blocks = (k_count + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError('launch too large')
    out = xp.empty((k_count,), dtype=real_np)
    precision = 'float' if dtype == np.dtype('float32') else 'double'
    kernel = _kernel('postprocess', 'radar_cross_section', precision, variant)
    kernel((blocks,), (threads,), (e_inf, out, np.int64(k_count), inc_val))
    return out
