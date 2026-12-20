"""One periodic, source-free Yee magnetic update on resident SoA arrays."""
from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = 'yee_magnetic_field_update_3d'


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



def yee_magnetic_field_update_3d(e, h, mu, spacing, dt, *, backend=None, implementation='default'):
    from ...registry.fdtd.yee_magnetic_field_update_3d import blocks, defaults, implementations
    if backend is None:
        backend = 'numpy' if isinstance(e, np.ndarray) else 'cuda' if hasattr(e, '__cuda_array_interface__') else None
    if backend is None:
        raise TypeError('expected NumPy or CuPy arrays')
    options = implementations(backend)
    if implementation == 'default':
        implementation = defaults[backend]
    if implementation not in options:
        raise ValueError('unsupported implementation')
    xp = np
    if backend == 'cuda':
        import cupy as xp
        device = xp.cuda.Device().id
    for a in (e, h, mu):
        if not isinstance(a, xp.ndarray):
            raise TypeError('all arrays must use the selected backend')
        if a.ndim != 4 or a.shape != e.shape or a.shape[0] != 3 or not a.size:
            raise ValueError('expected matching nonempty (3,nx,ny,nz) arrays')
        if a.dtype != e.dtype or a.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise TypeError('expected matching float32 or float64 arrays')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if not a.flags.c_contiguous or ptr % a.itemsize or (xp is not np and a.device.id != device):
            raise ValueError('expected aligned arrays on current device')
    if not isinstance(spacing, (tuple, list, np.ndarray)) or (isinstance(spacing,np.ndarray) and spacing.ndim != 1) or len(spacing) != 3:
        raise ValueError('spacing must contain dx, dy, dz')
    scalar = e.dtype.type
    steps = tuple(_positive(v, scalar) for v in spacing)
    dt = _positive(dt, scalar)
    if xp is np:
        out = np.empty_like(h)
        for c in range(3):
            b, d = (c+1)%3, (c+2)%3
            curl = (np.roll(e[d],-1,axis=b)-e[d])/steps[b]
            curl -= (np.roll(e[b],-1,axis=d)-e[b])/steps[d]
            out[c] = h[c] - dt * curl / mu[c]
        return out
    threads = blocks[implementation]
    grid = ((e.size // 3 if implementation == "cuda_fused" else e.size) + threads - 1) // threads
    if grid > 2**31-1:
        raise ValueError('grid exceeds CUDA x limit')
    out = xp.empty_like(h)
    dimensions = tuple(np.int64(n) for n in e.shape[1:])
    kernel = _kernel('float' if scalar is np.float32 else 'double', '_fused' if implementation == 'cuda_fused' else '')
    kernel((grid,), (threads,), (e,h,mu,out,*dimensions,*steps,dt))
    return out
