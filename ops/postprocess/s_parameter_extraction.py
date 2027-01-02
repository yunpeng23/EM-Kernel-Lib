"""Single-excitation S-parameter column extraction (postprocess.s_parameter_extraction).

Inputs (float32 or float64, C-contiguous, shared dtype):
  e, h: (2, 3, P, M) port surface peak phasors [Re/Im][xyz][port][sample]
  normal: (3, P, M) outward unit normal; weight: (P, M) area weights
  e_in, h_in: (2, 3, P, M) normalized incoming modes; e_out, h_out: outgoing modes
  exc: Python integer excitation port index in [0, P)
Output: newly allocated (2, P) array [Re/Im][port q] of S_{q,exc} = b_q / a_exc.
Uses dedicated launcher because reduction shape (2,P) and integer exc exceed _basic.apply.
"""
import numpy as np

from .._basic import _kernel, _registration

OP = 'postprocess.s_parameter_extraction'
NAME = 's_parameter_extraction'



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



def _phasor(v):
    v64 = v.astype(np.float64, copy=False)
    return v64[0] + 1j * v64[1]


def _numpy(e, h, normal, weight, e_in, h_in, e_out, h_out, exc):
    dtype = e.dtype
    ev = _phasor(e)
    hv = _phasor(h)
    n64 = normal.astype(np.float64, copy=False)
    w64 = weight.astype(np.float64, copy=False)

    def port_sum(em, hm):
        term = np.cross(ev, np.conj(_phasor(hm)), axis=0) + np.cross(np.conj(_phasor(em)), hv, axis=0)
        proj = term[0] * n64[0] + term[1] * n64[1] + term[2] * n64[2]
        return np.sum(proj * w64, axis=-1, dtype=np.complex128)

    b = 0.5 * port_sum(e_out, h_out)
    a_exc = -0.5 * port_sum(e_in, h_in)[exc]
    s = b / a_exc
    out = np.empty((2, ev.shape[1]), dtype=dtype)
    out[0] = s.real
    out[1] = s.imag
    return np.ascontiguousarray(out, dtype=dtype)


def s_parameter_extraction(e, h, normal, weight, e_in, h_in, e_out, h_out, exc, *, backend=None, implementation='default'):
    """Return complex S-parameter column (2, P) relative to excitation exc."""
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
    if e.ndim != 4 or e.shape[0] != 2 or e.shape[1] != 3 or e.shape[2] < 1 or e.shape[3] < 1:
        raise ValueError('e must have shape (2, 3, P, M) with P, M >= 1')
    p, m = e.shape[2], e.shape[3]
    if isinstance(exc, (bool, np.bool_)) or not isinstance(exc, (int, np.integer)):
        raise TypeError('exc must be an integer')
    exc = int(exc)
    if exc < 0 or exc >= p:
        raise ValueError('exc out of range')
    shapes = ((2, 3, p, m), (2, 3, p, m), (3, p, m), (p, m),
              (2, 3, p, m), (2, 3, p, m), (2, 3, p, m), (2, 3, p, m))
    arrays = (e, h, normal, weight, e_in, h_in, e_out, h_out)
    _check_arrays(arrays, e.dtype, shapes, backend, xp)
    reg = _registration(OP)
    implementation = _check_registration(reg, backend, implementation)
    if backend == 'numpy':
        return _numpy(e, h, normal, weight, e_in, h_in, e_out, h_out, exc)
    threads, variant = _block_config(reg, implementation)
    groups = min(max(1, (m + threads - 1) // threads), 64)
    total_blocks = p * groups
    if total_blocks > 2**31 - 1:
        raise ValueError('launch too large')
    out = xp.empty((2, p), dtype=e.dtype)
    scratch_b = xp.empty(2 * p * groups, dtype=e.dtype)
    scratch_a = xp.empty(2 * groups, dtype=e.dtype)
    counter = xp.zeros(1, dtype=np.int32)
    kernel = _kernel('postprocess', NAME, 'float' if e.dtype == np.dtype('float32') else 'double', variant)
    kernel((total_blocks,), (threads,),
           (e, h, normal, weight, e_in, h_in, e_out, h_out,
            scratch_b, scratch_a, counter, out,
            np.int64(p), np.int64(m), np.int64(groups), np.int64(exc)))
    return out
