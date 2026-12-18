from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAME = 'scalar_transverse_electric_2d'


@lru_cache(maxsize=None)
def _kernel(precision):
    import cupy as cp
    source = (ROOT / 'src' / 'fdfd' / (NAME + '.cu')).read_text()
    return cp.RawKernel(source, NAME, options=('--std=c++17', '-I' + str(ROOT / 'include'),
                                               '-DREAL_TYPE=' + precision))


def _array_stencil(a, p, xp, sliced=False):
    u = a['u']
    out = (1j * p['omega'] * p['mu'] * a['sigma'] - p['omega']**2 * p['mu'] * a['epsilon']) * u
    for axis, spacing in enumerate(p['spacing']):
        if sliced:
            # Scatter both directions, including length-one/two periodic axes.
            out += 2 * u / spacing**2
            lo, hi = [slice(None)] * 2, [slice(None)] * 2
            lo[axis], hi[axis] = slice(None, -1), slice(1, None)
            out[tuple(lo)] -= u[tuple(hi)] / spacing**2
            out[tuple(hi)] -= u[tuple(lo)] / spacing**2
            lo[axis], hi[axis] = 0, -1
            out[tuple(lo)] -= u[tuple(hi)] / spacing**2
            out[tuple(hi)] -= u[tuple(lo)] / spacing**2
        else:
            out -= (xp.roll(u, 1, axis) - 2 * u + xp.roll(u, -1, axis)) / spacing**2
    return out.astype(u.dtype, copy=False)


def scalar_transverse_electric_2d(u, sigma, epsilon, spacing, omega, mu, *,
                                  backend=None, implementation='default'):
    """Apply the periodic scalar TE operator to resident C-contiguous arrays."""
    from ...registry.fdfd.scalar_transverse_electric_2d import blocks, defaults, implementations

    if backend is None:
        backend = 'numpy' if isinstance(u, np.ndarray) else 'cuda'
    options = implementations(backend)
    if implementation == 'default':
        implementation = defaults[backend]
    if implementation not in options:
        raise ValueError('Unsupported implementation for backend')
    xp = np
    if backend == 'cuda':
        import cupy as xp
    for array in (u, sigma, epsilon):
        if not isinstance(array, xp.ndarray) or not array.flags.c_contiguous:
            raise ValueError('Expected contiguous arrays on the selected backend')
        if backend == 'cuda' and array.device.id != xp.cuda.Device().id:
            raise ValueError('Input must reside on current device')
    if u.ndim != 2 or not u.size or sigma.shape != u.shape or epsilon.shape != u.shape:
        raise ValueError('Expected matching nonempty 2D arrays')
    if u.dtype not in (np.complex64, np.complex128):
        raise TypeError('Expected complex64 or complex128 field')
    scalar = np.float32 if u.dtype == np.complex64 else np.float64
    if sigma.dtype != scalar or epsilon.dtype != scalar:
        raise TypeError('Material precision must match field')
    if len(spacing) != 2 or min(spacing) <= 0 or mu <= 0 or not np.isfinite((*spacing, mu, omega)).all():
        raise ValueError('Invalid grid or physical parameters')
    if implementation not in blocks:
        return _array_stencil(dict(u=u, sigma=sigma, epsilon=epsilon),
                              dict(spacing=spacing, omega=omega, mu=mu), xp,
                              implementation == 'array_slices')
    block = blocks[implementation]
    kernel = _kernel('float' if scalar is np.float32 else 'double')
    out = xp.empty_like(u)
    nx, nz = u.shape
    kernel(((u.size + block - 1) // block,), (block,),
           (u, sigma, epsilon, out, np.int64(nx), np.int64(nz),
            scalar(spacing[0]), scalar(spacing[1]), scalar(omega), scalar(mu)))
    return out
