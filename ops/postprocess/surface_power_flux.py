"""Time-averaged active power through a directed surface (postprocess.surface_power_flux).

Inputs (all float32 or float64, C-contiguous, one shared dtype):
  e, h: (2, 3, M) peak phasors [Re/Im][x,y,z][sample], V/m and A/m
  normal: (3, M) unit outward normal
  weight: (M,) area quadrature weights in m^2 (> 0 guaranteed by caller)
Output: newly allocated 0-d array () in W:
  P = 0.5 * Re sum_m w_m ((E_m x H_m*) . n_m)
CUDA launches kernel surface_power_flux (cuda_b256) on the current stream; NumPy uses numpy_roll.
"""
import numpy as np

from .._basic import _kernel, _registration

OP = 'postprocess.surface_power_flux'
NAME = 'surface_power_flux'



def _check_arrays(arrays, dtype, shapes, backend, xp):
    device_id = xp.cuda.Device().id if backend == 'cuda' else None
    for value, shape in zip(arrays, shapes):
        if not isinstance(value, xp.ndarray) or value.dtype != dtype:
            raise TypeError('mixed array type or precision')
        if value.shape != shape or not value.flags.c_contiguous:
            raise ValueError('invalid field shape or layout')
        ptr = value.ctypes.data if xp is np else value.data.ptr
        if ptr % value.itemsize:
            raise ValueError('unaligned field')
        if backend == 'cuda' and value.device.id != device_id:
            raise ValueError('array must reside on the current CUDA device')


def _check_registration(reg, backend, implementation):
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in reg.implementations(backend):
        raise ValueError('unknown implementation')
    return implementation


def _block_config(reg, implementation):
    entry = reg.blocks[implementation]
    if isinstance(entry, (tuple, list)):
        threads = int(entry[0])
        variant = str(entry[2]) if len(entry) > 2 and entry[2] is not None else ''
    else:
        threads = int(entry)
        variant = ''
    if threads < 1 or threads > 1024 or (threads & (threads - 1)):
        raise ValueError('block size must be a power of two in [1, 1024]')
    return threads, variant



def _numpy(e, h, normal, weight):
    dtype = e.dtype
    e64 = e.astype(np.float64, copy=False)
    h64 = h.astype(np.float64, copy=False)
    n64 = normal.astype(np.float64, copy=False)
    w64 = weight.astype(np.float64, copy=False)
    sx = (e64[0, 1] * h64[0, 2] + e64[1, 1] * h64[1, 2]) - (e64[0, 2] * h64[0, 1] + e64[1, 2] * h64[1, 1])
    sy = (e64[0, 2] * h64[0, 0] + e64[1, 2] * h64[1, 0]) - (e64[0, 0] * h64[0, 2] + e64[1, 0] * h64[1, 2])
    sz = (e64[0, 0] * h64[0, 1] + e64[1, 0] * h64[1, 1]) - (e64[0, 1] * h64[0, 0] + e64[1, 1] * h64[1, 0])
    total = np.sum(w64 * (n64[0] * sx + n64[1] * sy + n64[2] * sz), dtype=np.float64)
    return np.array(total * 0.5, dtype=dtype)


def surface_power_flux(e, h, normal, weight, *, backend=None, implementation='default'):
    """Return time-averaged active power in W as a new 0-d array of input dtype."""
    if backend is None:
        backend = 'numpy' if isinstance(e, np.ndarray) else 'cuda'
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    if backend == 'numpy':
        xp = np
    else:
        import cupy as xp
    if not isinstance(e, xp.ndarray):
        raise TypeError('expected arrays on the selected backend')
    if e.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('expected float32 or float64 arrays')
    if e.ndim != 3 or e.shape[0] != 2 or e.shape[1] != 3 or e.shape[2] < 1:
        raise ValueError('e must have shape (2, 3, M) with M >= 1')
    m = e.shape[2]
    shapes = ((2, 3, m), (2, 3, m), (3, m), (m,))
    _check_arrays((e, h, normal, weight), e.dtype, shapes, backend, xp)
    reg = _registration(OP)
    implementation = _check_registration(reg, backend, implementation)
    if backend == 'numpy':
        return _numpy(e, h, normal, weight)
    threads, variant = _block_config(reg, implementation)
    groups = min((m + threads - 1) // threads, 1024)
    if groups < 1:
        groups = 1
    out = xp.empty((), dtype=e.dtype)
    scratch = xp.empty(groups, dtype=e.dtype)
    counter = xp.zeros(1, dtype=np.int32)
    kernel = _kernel('postprocess', NAME, 'float' if e.dtype == np.dtype('float32') else 'double', variant)
    kernel((groups,), (threads,), (e, h, normal, weight, scratch, counter, out, np.int64(m)))
    return out
