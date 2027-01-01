"""Periodic forward Yee curl on a nonuniform per-index step grid.

The field is a C-contiguous (3, nx, ny, nz) float32/float64 SoA array.
hx, hy and hz are one-dimensional arrays of the same dtype/device with
lengths nx, ny and nz; h_a[q] is the positive forward step from axis index q
to q+1 with periodic wrap.  The returned array has the same shape, dtype and
device and is independently allocated.  The kernel reads the denominator at
the base index of each forward difference and skips the division on an axis
of length one.  CUDA failures are raised, never replaced by the NumPy path.
"""
import numpy as np

from .._basic import _kernel, _registration

OP = 'fdtd.yee_nonuniform_curl_3d'


def _numpy(field, hx, hy, hz):
    def forward(field_component, axis, steps):
        if field_component.shape[axis] == 1:
            return np.zeros_like(field_component)
        shape = [1, 1, 1]
        shape[axis] = -1
        return ((np.roll(field_component, -1, axis=axis) - field_component)
                / steps.reshape(shape))

    out = np.empty_like(field)
    out[0] = forward(field[2], 1, hy) - forward(field[1], 2, hz)
    out[1] = forward(field[0], 2, hz) - forward(field[2], 0, hx)
    out[2] = forward(field[1], 0, hx) - forward(field[0], 1, hy)
    return out


def _aligned(array, xp):
    pointer = array.ctypes.data if xp is np else array.data.ptr
    return pointer % array.itemsize == 0


def yee_nonuniform_curl_3d(field, hx, hy, hz, *,
                           backend=None, implementation='default'):
    """Return the forward curl of field without modifying any input array."""
    first = field
    if backend is None:
        backend = 'numpy' if isinstance(first, np.ndarray) else 'cuda'
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError('unknown backend')

    # Same array-contract checks as ops._basic.apply, specialised for the
    # three one-dimensional step arrays that cannot share the field shape.
    if not isinstance(first, xp.ndarray) or first.dtype not in (
            np.dtype('float32'), np.dtype('float64')):
        raise TypeError('expected float32 or float64 on the requested backend')
    if first.ndim != 4 or first.shape[0] != 3 or not all(first.shape[1:]):
        raise ValueError('expected nonempty (3,nx,ny,nz) field')
    if not first.flags.c_contiguous or not _aligned(first, xp):
        raise ValueError('expected aligned C-contiguous field')
    if backend == 'cuda' and first.device.id != xp.cuda.Device().id:
        raise ValueError('wrong CUDA device')

    nx, ny, nz = (int(n) for n in first.shape[1:])
    for array, length in ((hx, nx), (hy, ny), (hz, nz)):
        if not isinstance(array, xp.ndarray) or array.dtype != first.dtype:
            raise TypeError('mixed array type or precision')
        if (array.ndim != 1 or array.shape[0] != length
                or not array.flags.c_contiguous):
            raise ValueError('step arrays must be 1-D C-contiguous '
                             'with matching axis lengths')
        if not _aligned(array, xp):
            raise ValueError('expected aligned C-contiguous step arrays')
        if backend == 'cuda' and array.device.id != xp.cuda.Device().id:
            raise ValueError('wrong CUDA device')

    reg = _registration(OP)
    if implementation == 'default':
        implementation = reg.defaults[backend]
    if implementation not in reg.implementations(backend):
        raise ValueError('unknown implementation')

    if xp is np:
        return np.array(_numpy(field, hx, hy, hz), dtype=first.dtype,
                        order='C', copy=True)

    entry = reg.blocks[implementation]
    if isinstance(entry, (tuple, list)):
        threads = int(entry[0])
        items = int(entry[1]) if len(entry) > 1 else 1
        variant = entry[2] if len(entry) > 2 else ''
    else:
        threads, items, variant = int(entry), 1, ''
    if items != 1:
        raise ValueError('unsupported items per thread')
    count = nx * ny * nz
    blocks = (count + threads - 1) // threads
    if blocks > 2**31 - 1:
        raise ValueError('launch too large')

    out = xp.empty_like(first)
    precision = 'float' if first.dtype == np.float32 else 'double'
    category, name = OP.split('.')
    kernel = _kernel(category, name, precision, variant)
    dims = tuple(np.int64(n) for n in (nx, ny, nz))
    kernel((blocks,), (threads,), (field, hx, hy, hz, out, *dims))
    return out
