"""Trilinear interpolation of Yee E or H fields from staggered positions to arbitrary physical points.

This operator uses a dedicated launcher because points (N,3) and field (3,nx,ny,nz)
have different shapes/ranks, output is (3,N), and kind is a string keyword.
It reuses _basic._kernel and _basic._registration. Add a registry module
registry/fdtd/yee_field_interpolation_3d.py with defaults
{'cuda': 'cuda_b256', 'numpy': 'numpy_roll'} and blocks {'cuda_b256': 256}.
"""
from numbers import Real

import numpy as np

from .._basic import _kernel, _registration

OP = 'fdtd.yee_field_interpolation_3d'
_DEFAULTS = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
_BLOCKS = {'cuda_b256': 256}
_FALLBACK_IMPLEMENTATIONS = {
    'cuda': {'cuda_b256': 'one query point per thread, 256 threads'},
    'numpy': {'numpy_roll': 'vectorized NumPy periodic trilinear interpolation'},
}


def _resolve(backend, implementation):
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        defaults = _DEFAULTS
        options = _FALLBACK_IMPLEMENTATIONS[backend]
        blocks = _BLOCKS
    else:
        defaults = reg.defaults
        options = reg.implementations(backend)
        blocks = reg.blocks
    key = defaults[backend] if implementation == 'default' else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError('unknown implementation')
    return key, blocks.get(key, 256)


def _threads(block):
    if isinstance(block, (tuple, list)):
        return int(block[0])
    return int(block)


def _triple(value, name, scalar, positive):
    if not isinstance(value, (tuple, list, np.ndarray)) or np.ndim(value) != 1 or len(value) != 3:
        raise ValueError('three ' + name + ' values required')
    converted = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise TypeError('real host ' + name + ' required')
        try:
            with np.errstate(over='ignore', under='ignore'):
                number = scalar(item)
        except (OverflowError, ValueError):
            raise ValueError('invalid ' + name)
        if not np.isfinite(number) or (positive and number <= 0):
            raise ValueError('invalid ' + name)
        converted.append(number)
    return tuple(converted)


def _validate(field, points, spacing, origin, kind, backend):
    if not isinstance(kind, str) or kind not in ('E', 'H'):
        raise ValueError("kind must be 'E' or 'H'")
    if backend is None:
        backend = 'numpy' if isinstance(field, np.ndarray) else 'cuda'
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')

    if not isinstance(field, xp.ndarray):
        raise TypeError('expected a field array on the selected backend')
    if field.dtype not in (np.float32, np.float64):
        raise TypeError('expected float32 or float64 field')
    if field.ndim != 4 or field.shape[0] != 3 or any(size < 1 for size in field.shape[1:]):
        raise ValueError('expected field shape (3,nx,ny,nz) with positive sizes')
    if not field.flags.c_contiguous:
        raise ValueError('field must be C contiguous')
    pointer = field.ctypes.data if xp is np else field.data.ptr
    if pointer % field.itemsize:
        raise ValueError('unaligned field array')

    if not isinstance(points, xp.ndarray):
        raise TypeError('expected a points array on the selected backend')
    if points.dtype != field.dtype:
        raise TypeError('field and points must share precision')
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 1:
        raise ValueError('expected points shape (N,3) with N>=1')
    if not points.flags.c_contiguous:
        raise ValueError('points must be C contiguous')
    pointer = points.ctypes.data if xp is np else points.data.ptr
    if pointer % points.itemsize:
        raise ValueError('unaligned points array')

    if backend == 'cuda':
        device = xp.cuda.Device().id
        if field.device.id != device or points.device.id != device:
            raise ValueError('wrong CUDA device')

    scalar = field.dtype.type
    spacing_values = _triple(spacing, 'spacing', scalar, positive=True)
    origin_values = _triple(origin, 'origin', scalar, positive=False)
    return xp, backend, spacing_values, origin_values, 1 if kind == 'H' else 0


def _periodic_axis(u, size, dtype):
    floor_u = np.floor(u)
    fraction = u - floor_u
    if np.all(np.abs(floor_u) < (1 << 62)):
        base = np.mod(floor_u.astype(np.int64), np.int64(size))
    else:
        base = np.mod(floor_u, np.asarray(size, dtype=floor_u.dtype)).astype(np.int64)
    nxt = base + 1
    nxt = np.where(nxt == size, 0, nxt)
    return base, nxt, fraction


def _numpy_trilinear(field, points, spacing, origin, magnetic):
    dtype = field.dtype
    _, nx, ny, nz = field.shape
    N = points.shape[0]
    out = np.empty((3, N), dtype=dtype)
    dx, dy, dz = spacing
    ox, oy, oz = origin
    px, py, pz = points[:, 0], points[:, 1], points[:, 2]
    zero = dtype.type(0.0)
    half = dtype.type(0.5)
    one = dtype.type(1.0)
    for c in range(3):
        if magnetic:
            half_x, half_y, half_z = c != 0, c != 1, c != 2
        else:
            half_x, half_y, half_z = c == 0, c == 1, c == 2
        ux = (px - ox) / dx - (half if half_x else zero)
        uy = (py - oy) / dy - (half if half_y else zero)
        uz = (pz - oz) / dz - (half if half_z else zero)
        ib, i1, fx = _periodic_axis(ux, nx, dtype)
        jb, j1, fy = _periodic_axis(uy, ny, dtype)
        kb, k1, fz = _periodic_axis(uz, nz, dtype)
        wx0 = one - fx
        wx1 = fx
        wy0 = one - fy
        wy1 = fy
        wz0 = one - fz
        wz1 = fz
        w000 = (wx0 * wy0) * wz0
        w001 = (wx0 * wy0) * wz1
        w010 = (wx0 * wy1) * wz0
        w011 = (wx0 * wy1) * wz1
        w100 = (wx1 * wy0) * wz0
        w101 = (wx1 * wy0) * wz1
        w110 = (wx1 * wy1) * wz0
        w111 = (wx1 * wy1) * wz1
        out[c] = (
            w000 * field[c, ib, jb, kb] +
            w001 * field[c, ib, jb, k1] +
            w010 * field[c, ib, j1, kb] +
            w011 * field[c, ib, j1, k1] +
            w100 * field[c, i1, jb, kb] +
            w101 * field[c, i1, jb, k1] +
            w110 * field[c, i1, j1, kb] +
            w111 * field[c, i1, j1, k1]
        )
    return out


def yee_field_interpolation_3d(field, points, spacing, origin, *, kind='E', backend=None, implementation='default'):
    xp, backend, spacing_values, origin_values, magnetic = _validate(
        field, points, spacing, origin, kind, backend)
    key, block = _resolve(backend, implementation)
    if backend == 'numpy':
        return _numpy_trilinear(field, points, spacing_values, origin_values, magnetic)

    _, nx, ny, nz = field.shape
    N = points.shape[0]
    threads = _threads(block)
    blocks = (N + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError('launch too large')
    out = xp.empty((3, N), dtype=field.dtype)
    precision = 'float' if field.dtype == np.float32 else 'double'
    kernel = _kernel('fdtd', OP.split('.')[1], precision, '')
    dx, dy, dz = spacing_values
    ox, oy, oz = origin_values
    kernel((blocks,), (threads,), (
        field, points, out,
        np.int64(nx), np.int64(ny), np.int64(nz), np.int64(N),
        dx, dy, dz, ox, oy, oz, np.int64(magnetic)))
    return out
