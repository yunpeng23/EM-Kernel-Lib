"""One axis-aligned +z slab TFSF plane-wave step on Yee SoA fields.

Inputs
------
e, h, epsilon, sigma, mu : (3, nx, ny, nz)
    C-contiguous float32/float64 SoA arrays on one backend/device.
inc_e, inc_h : (nz,)
    Incident Ex at E^n (z integer positions) and Hy at H^{n+1/2}
    (z half-integer positions), same dtype as the field arrays.
spacing : (dx, dy, dz), dt : positive finite host reals.
k_lo, k_hi : integer z bounds of the total-field slab,
    0 <= k_lo <= k_hi < nz.

Returns
-------
out : (6, nx, ny, nz) new independent array
    out[0:3] = E^{n+1}, out[3:6] = H^{n+1/2}.

The public ``_basic.apply`` contract is not used because ``inc_e``/``inc_h``
have rank 1 shape ``(nz,)`` and ``k_lo``/``k_hi`` are host integers.  This
module keeps its own validation/launch adapter but reuses ``_basic._kernel``
and ``_basic._registration`` for kernel caching and registry lookup.
"""
from numbers import Real

import numpy as np

from .._basic import _kernel, _registration

OP = 'fdtd.plane_wave_tfsf_3d'
_NAME = 'plane_wave_tfsf_3d'


def _positive(value, scalar):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError('spacing and dt must contain real host scalars')
    try:
        with np.errstate(over='ignore', under='ignore'):
            result = scalar(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise ValueError('step outside dtype range') from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError('steps must be positive and finite in field precision')
    return result


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(name + ' must be an integer')
    return int(value)


def _validate(arrays, spacing, dt, k_lo, k_hi, backend, implementation):
    e, h, epsilon, sigma, mu, inc_e, inc_h = arrays
    if backend is None:
        if isinstance(e, np.ndarray):
            backend = 'numpy'
        elif hasattr(e, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected NumPy or CuPy arrays')
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')
    if not isinstance(e, xp.ndarray):
        raise TypeError('expected arrays on the selected backend')
    dtype = e.dtype
    if dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('expected float32 or float64 arrays')
    if e.ndim != 4 or e.shape[0] != 3 or not e.size or not all(e.shape[1:]):
        raise ValueError('expected nonempty (3,nx,ny,nz) arrays')
    shape = e.shape
    nz = shape[3]
    device = xp.cuda.Device().id if backend == 'cuda' else None
    for a in (e, h, epsilon, sigma, mu):
        if not isinstance(a, xp.ndarray):
            raise TypeError('expected arrays on the selected backend')
        if a.dtype != dtype:
            raise TypeError('mixed array type or precision')
        if a.shape != shape:
            raise ValueError('expected matching (3,nx,ny,nz) shapes')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if not a.flags.c_contiguous or ptr % a.itemsize:
            raise ValueError('expected aligned C-contiguous arrays')
        if backend == 'cuda' and a.device.id != device:
            raise ValueError('wrong CUDA device')
    for a in (inc_e, inc_h):
        if not isinstance(a, xp.ndarray):
            raise TypeError('expected arrays on the selected backend')
        if a.dtype != dtype:
            raise TypeError('mixed array type or precision')
        if a.ndim != 1 or a.shape != (nz,):
            raise ValueError('incident arrays must have shape (nz,)')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if not a.flags.c_contiguous or ptr % a.itemsize:
            raise ValueError('expected aligned C-contiguous arrays')
        if backend == 'cuda' and a.device.id != device:
            raise ValueError('wrong CUDA device')
    if (not isinstance(spacing, (tuple, list, np.ndarray))
            or (isinstance(spacing, np.ndarray) and spacing.ndim != 1)
            or len(spacing) != 3):
        raise ValueError('spacing must contain dx, dy, dz')
    scalar = dtype.type
    steps = tuple(_positive(v, scalar) for v in spacing)
    dt = _positive(dt, scalar)
    lo = _integer(k_lo, 'k_lo')
    hi = _integer(k_hi, 'k_hi')
    if not (0 <= lo <= hi < nz):
        raise ValueError('k_lo and k_hi must satisfy 0 <= k_lo <= k_hi < nz')
    reg = _registration(OP)
    options = reg.implementations(backend)
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in options:
        raise ValueError('unknown implementation')
    return xp, backend, steps, dt, lo, hi, reg, implementation


def _numpy(e, h, epsilon, sigma, mu, inc_e, inc_h,
           dx, dy, dz, dt, k_lo, k_hi):
    dtype = e.dtype
    e = e.astype(np.float64, copy=False)
    h = h.astype(np.float64, copy=False)
    epsilon = epsilon.astype(np.float64, copy=False)
    sigma = sigma.astype(np.float64, copy=False)
    mu = mu.astype(np.float64, copy=False)
    inc_e = inc_e.astype(np.float64, copy=False)
    inc_h = inc_h.astype(np.float64, copy=False)
    dt = float(dt)
    dx, dy, dz = float(dx), float(dy), float(dz)

    nz = e.shape[3]
    k = np.arange(nz)
    t = np.where((k >= k_lo) & (k <= k_hi), 1.0, 0.0)
    t_next = np.roll(t, -1)
    t_prev = np.roll(t, 1)
    inc_e_next = np.roll(inc_e, -1)
    inc_h_prev = np.roll(inc_h, 1)

    def fwd(f, axis, step):
        return (np.roll(f, -1, axis=axis) - f) / step

    def bwd(f, axis, step):
        return (f - np.roll(f, 1, axis=axis)) / step

    ex, ey, ez = e[0], e[1], e[2]
    hx, hy, hz = h[0], h[1], h[2]
    mux, muy, muz = mu[0], mu[1], mu[2]

    # H^{n+1/2}: only H_y carries the Ex^{inc} interface correction.
    tilde_ex_zp = np.roll(ex, -1, axis=2) + (t - t_next) * inc_e_next
    hx_new = hx - dt * (fwd(ez, 1, dy) - fwd(ey, 2, dz)) / mux
    hy_new = hy - dt * ((tilde_ex_zp - ex) / dz - fwd(ez, 0, dx)) / muy
    hz_new = hz - dt * (fwd(ey, 0, dx) - fwd(ex, 1, dy)) / muz

    # E^{n+1}: only E_x carries the Hy^{inc} interface correction.
    hat_hy_zm = np.roll(hy_new, 1, axis=2) + (t - t_prev) * inc_h_prev
    curl_x = (hat_hy_zm - hy_new) / dz + bwd(hz_new, 1, dy)
    curl_y = bwd(hx_new, 2, dz) - bwd(hz_new, 0, dx)
    curl_z = bwd(hy_new, 0, dx) - bwd(hx_new, 1, dy)

    epsx, epsy, epsz = epsilon[0], epsilon[1], epsilon[2]
    sigx, sigy, sigz = sigma[0], sigma[1], sigma[2]
    lx = sigx * (dt * 0.5)
    ly = sigy * (dt * 0.5)
    lz = sigz * (dt * 0.5)
    ex_new = ((epsx - lx) * ex + dt * curl_x) / (epsx + lx)
    ey_new = ((epsy - ly) * ey + dt * curl_y) / (epsy + ly)
    ez_new = ((epsz - lz) * ez + dt * curl_z) / (epsz + lz)

    out = np.stack((ex_new, ey_new, ez_new, hx_new, hy_new, hz_new), axis=0)
    return out.astype(dtype, copy=False)


def plane_wave_tfsf_3d(e, h, epsilon, sigma, mu, inc_e, inc_h,
                      spacing, dt, k_lo, k_hi, *,
                      backend=None, implementation='default'):
    """Return packed (E^{n+1}, H^{n+1/2}) for a +z slab TFSF step.

    The output has shape (6,nx,ny,nz) and never aliases or modifies inputs.
    CUDA runs on the current device and stream and raises on failure instead
    of falling back to NumPy.  Callers supply finite arrays, epsilon > 0,
    mu > 0 and sigma >= 0; the validation layer checks sample domains.
    """
    arrays = (e, h, epsilon, sigma, mu, inc_e, inc_h)
    (xp, backend, steps, dt, lo, hi, reg,
     implementation) = _validate(arrays, spacing, dt, k_lo, k_hi,
                                 backend, implementation)
    if xp is np:
        return _numpy(*arrays, *steps, dt, lo, hi)
    nx, ny, nz = (int(v) for v in e.shape[1:])
    info = reg.blocks[implementation]
    if isinstance(info, (tuple, list)):
        if len(info) < 3 or info[1] != 1:
            raise ValueError('unsupported kernel block configuration')
        threads, variant = int(info[0]), str(info[2])
    else:
        threads, variant = int(info), ''
    count = 3 * nx * ny * nz
    grid = (count + threads - 1) // threads
    if grid > 2**31 - 1:
        raise ValueError('launch too large')
    precision = 'float' if e.dtype == np.float32 else 'double'
    kernel = _kernel('fdtd', _NAME, precision, variant)
    out = xp.empty((6, nx, ny, nz), dtype=e.dtype)
    kernel((grid,), (threads,), (
        e, h, epsilon, sigma, mu, inc_e, inc_h, out,
        np.int64(nx), np.int64(ny), np.int64(nz),
        steps[0], steps[1], steps[2], dt,
        np.int64(lo), np.int64(hi)))
    return out
