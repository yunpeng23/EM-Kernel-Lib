"""Equivalent-current near-to-far-field transform with split real planes."""
from numbers import Real

import numpy as np

from .._basic import _kernel, _registration

_DTYPES = (np.dtype('float32'), np.dtype('float64'))


def _backend_for(first, backend):
    if backend is None:
        backend = 'numpy' if isinstance(first, np.ndarray) else 'cuda'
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
    return np.float64(value)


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

OP = 'postprocess.near_to_far_field'


def _numpy(e, h, position, normal, weight, theta, phi, k, eta):
    dtype = e.dtype
    # All phase, projection and reduction arithmetic uses float64 for both
    # input precisions; only the final output planes are cast to dtype.
    e64 = e.astype(np.float64, copy=False)
    h64 = h.astype(np.float64, copy=False)
    position64 = position.astype(np.float64, copy=False)
    normal64 = normal.astype(np.float64, copy=False)
    weight64 = weight.astype(np.float64, copy=False)
    theta64 = theta.astype(np.float64, copy=False)
    phi64 = phi.astype(np.float64, copy=False)
    kr = float(k)
    etar = float(eta)
    k_count = int(theta.shape[0])

    nx, ny, nz = normal64[0], normal64[1], normal64[2]
    hxr, hyr, hzr = h64[0, 0], h64[0, 1], h64[0, 2]
    hxi, hyi, hzi = h64[1, 0], h64[1, 1], h64[1, 2]
    j_re = (ny * hzr - nz * hyr, nz * hxr - nx * hzr, nx * hyr - ny * hxr)
    j_im = (ny * hzi - nz * hyi, nz * hxi - nx * hzi, nx * hyi - ny * hxi)

    exr, eyr, ezr = e64[0, 0], e64[0, 1], e64[0, 2]
    exi, eyi, ezi = e64[1, 0], e64[1, 1], e64[1, 2]
    # M_eq = -(n x E)
    l_re = (nz * eyr - ny * ezr, nx * ezr - nz * exr, ny * exr - nx * eyr)
    l_im = (nz * eyi - ny * ezi, nx * ezi - nz * exi, ny * exi - nx * eyi)

    pos_x, pos_y, pos_z = position64[0], position64[1], position64[2]
    w_row = weight64[None, :]
    out = np.empty((2, 2, k_count), dtype=dtype)
    four_pi = 4.0 * np.pi

    for start in range(0, k_count, 256):
        stop = min(k_count, start + 256)
        th = theta64[start:stop]
        ph = phi64[start:stop]
        st, ct = np.sin(th), np.cos(th)
        sp, cp = np.sin(ph), np.cos(ph)
        rx, ry, rz = st * cp, st * sp, ct
        tx, ty, tz = ct * cp, ct * sp, -st
        px, py = -sp, cp

        phase = kr * (rx[:, None] * pos_x[None, :] +
                      ry[:, None] * pos_y[None, :] +
                      rz[:, None] * pos_z[None, :])
        phase_weight = w_row * np.exp(1j * phase)
        def integrate(real, imag):
            values = [np.sum(phase_weight * (a + 1j * b), axis=-1)
                      for a, b in zip(real, imag)]
            return [v.real for v in values], [v.imag for v in values]
        nr, ni = integrate(j_re, j_im)
        lr, li = integrate(l_re, l_im)

        r_comps = (rx, ry, rz)
        rdn_re = nr[0] * rx + nr[1] * ry + nr[2] * rz
        rdn_im = ni[0] * rx + ni[1] * ry + ni[2] * rz
        np_re = [nr[c] - r_comps[c] * rdn_re for c in range(3)]
        np_im = [ni[c] - r_comps[c] * rdn_im for c in range(3)]

        cross_re = (lr[1] * rz - lr[2] * ry,
                    lr[2] * rx - lr[0] * rz,
                    lr[0] * ry - lr[1] * rx)
        cross_im = (li[1] * rz - li[2] * ry,
                    li[2] * rx - li[0] * rz,
                    li[0] * ry - li[1] * rx)
        w_re = [etar * np_re[c] + cross_re[c] for c in range(3)]
        w_im = [etar * np_im[c] + cross_im[c] for c in range(3)]

        dt_re = w_re[0] * tx + w_re[1] * ty + w_re[2] * tz
        dt_im = w_im[0] * tx + w_im[1] * ty + w_im[2] * tz
        dp_re = w_re[0] * px + w_re[1] * py
        dp_im = w_im[0] * px + w_im[1] * py

        alpha = kr / four_pi
        out[0, 0, start:stop] = alpha * dt_im
        out[1, 0, start:stop] = -alpha * dt_re
        out[0, 1, start:stop] = alpha * dp_im
        out[1, 1, start:stop] = -alpha * dp_re
    return out


def near_to_far_field(e, h, position, normal, weight, theta, phi, k, eta, *,
                      backend=None, implementation='default'):
    """Compute E_inf planes (2, 2, K) from split Re/Im surface fields (2, 3, M)."""
    backend, xp = _backend_for(e, backend)
    dtype = getattr(e, 'dtype', None)
    if dtype not in _DTYPES:
        raise TypeError('e must be float32 or float64')
    if not isinstance(e, xp.ndarray):
        raise TypeError('expected e on the selected backend')
    if e.ndim != 3 or e.shape[0] != 2 or e.shape[1] != 3 or e.shape[2] < 1:
        raise ValueError('e must have shape (2, 3, M) with M >= 1')
    if not isinstance(theta, xp.ndarray):
        raise TypeError('expected theta on the selected backend')
    if theta.ndim != 1 or theta.shape[0] < 1:
        raise ValueError('theta must have shape (K,) with K >= 1')
    m_count = int(e.shape[2])
    k_count = int(theta.shape[0])
    real_dtype = np.dtype(dtype)

    _check_array(xp, backend, e, 'e', real_dtype, (2, 3, m_count))
    _check_array(xp, backend, h, 'h', real_dtype, (2, 3, m_count))
    _check_array(xp, backend, position, 'position', real_dtype, (3, m_count))
    _check_array(xp, backend, normal, 'normal', real_dtype, (3, m_count))
    _check_array(xp, backend, weight, 'weight', real_dtype, (m_count,))
    _check_array(xp, backend, theta, 'theta', real_dtype, (k_count,))
    _check_array(xp, backend, phi, 'phi', real_dtype, (k_count,))

    k_val = _positive_scalar('k', k, real_dtype)
    eta_val = _positive_scalar('eta', eta, real_dtype)
    reg = _registration(OP)
    impl = _resolve_impl(reg, backend, implementation)
    if backend == 'numpy':
        return _numpy(e, h, position, normal, weight, theta, phi, k_val, eta_val)

    threads, variant = _launch_spec(reg, impl)
    blocks = (k_count + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError('launch too large')
    out = xp.empty((2, 2, k_count), dtype=real_dtype)
    precision = 'float' if real_dtype == np.dtype('float32') else 'double'
    kernel = _kernel('postprocess', 'near_to_far_field', precision, variant)
    kernel((blocks,), (threads,),
           (e, h, position, normal, weight, theta, phi, out,
            np.int64(m_count), np.int64(k_count), k_val, eta_val))
    return out
