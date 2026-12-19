"""One periodic, source-free Yee electric update on resident SoA arrays."""
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = 'yee_electric_field_update_3d'


@lru_cache(maxsize=8)
def _kernel(precision, suffix=''):
    import cupy as cp
    source = (ROOT / 'src' / 'fdtd' / (NAME + suffix + '.cu')).read_text()
    return cp.RawKernel(source, NAME, options=('--std=c++17', '-I' + str(ROOT / 'include'),
                                               '-DREAL_TYPE=' + precision))


def _positive(value, scalar):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError('spacing and dt must contain real host scalars')
    try:
        with np.errstate(over='ignore', under='ignore'):
            result = scalar(value)
    except OverflowError as exc:
        raise ValueError('step outside dtype range') from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError('steps must be positive and finite in field precision')
    return result


def yee_electric_field_update_3d(e, h, epsilon, sigma, spacing, dt, *,
                                 backend=None, implementation='default'):
    """Return E(n+1) from E(n) and H(n+1/2), without changing input arrays.

    Shape (3,nx,ny,nz), C order, SI units. Callers supply finite samples,
    positive absolute permittivity and nonnegative conductivity at E edges.
    CUDA runs on the current device and stream without a field-value scan.
    """
    from ...registry.fdtd.yee_electric_field_update_3d import blocks, defaults, implementations
    if backend is None:
        if isinstance(e, np.ndarray):
            backend = 'numpy'
        elif hasattr(e, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected NumPy or CuPy arrays')
    options = implementations(backend)
    if implementation == 'default':
        implementation = defaults[backend]
    if implementation not in options:
        raise ValueError('unsupported implementation for backend')
    xp = np
    if backend == 'cuda':
        import cupy as xp
        device = xp.cuda.Device().id
    for a in (e, h, epsilon, sigma):
        if not isinstance(a, xp.ndarray):
            raise TypeError('all arrays must use the selected backend')
        if a.ndim != 4 or a.shape != e.shape or a.shape[0] != 3 or not a.size:
            raise ValueError('expected matching nonempty (3,nx,ny,nz) arrays')
        if a.dtype != e.dtype or a.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise TypeError('expected matching float32 or float64 arrays')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if not a.flags.c_contiguous or ptr % a.itemsize:
            raise ValueError('expected aligned C-contiguous arrays')
        if xp is not np and a.device.id != device:
            raise ValueError('expected aligned C-contiguous arrays on the current device')
    if (not isinstance(spacing, (tuple, list, np.ndarray))
            or (isinstance(spacing, np.ndarray) and spacing.ndim != 1) or len(spacing) != 3):
        raise ValueError('spacing must contain dx, dy, dz')
    scalar = e.dtype.type
    steps = tuple(_positive(v, scalar) for v in spacing)
    dt = _positive(dt, scalar)
    if xp is np:
        out = np.empty_like(e)
        for c in range(3):
            b, d = (c + 1) % 3, (c + 2) % 3
            curl = (h[d] - np.roll(h[d], 1, axis=b)) / steps[b]
            curl -= (h[b] - np.roll(h[b], 1, axis=d)) / steps[d]
            loss = sigma[c] * dt * scalar(0.5)
            out[c] = ((epsilon[c] - loss) * e[c] + dt * curl) / (epsilon[c] + loss)
        return out
    threads = blocks[implementation]
    grid = (e.size + threads - 1) // threads
    if grid > 2**31 - 1:
        raise ValueError('grid exceeds CUDA x limit')
    out = xp.empty_like(e)
    dimensions = tuple(np.int64(n) for n in e.shape[1:])
    if implementation == 'cuda_opt20':
        nx, ny, nz = e.shape[1:]
        precision = 'float' if scalar is np.float32 else 'double'
        args = (e, h, epsilon, sigma, out, *dimensions, *steps, dt)
        if (ny+3)//4 <= 65535 and (nx+0)//1 <= 65535:
            kernel = _kernel(precision, '_xyz128')
            kernel(((nz+31)//32, (ny+3)//4, (nx+0)//1), (32,4,1), args)
            return out
        kernel = _kernel(precision, '_cell')
        kernel(((nx*ny*nz+threads-1)//threads,), (threads,), args)
        return out
    kernel = _kernel('float' if scalar is np.float32 else 'double')
    kernel((grid,), (threads,), (e, h, epsilon, sigma, out, *dimensions, *steps, dt))
    return out
