"""Centroid physical electric field recovery from Nedelec edge DOFs (fem_field_recovery)."""
import numpy as np

from .._basic import _kernel, _registration

OP = 'fem.fem_field_recovery'
NAME = 'fem_field_recovery'


def _threads(reg, implementation):
    block = reg.blocks.get(implementation, 256)
    if isinstance(block, dict):
        block = block.get('threads', block.get('block', 256))
    if isinstance(block, (tuple, list)):
        block = block[0]
    threads = int(block)
    if threads <= 0:
        raise ValueError('invalid block size')
    return threads


def _resolve(backend, implementation, first):
    if backend is None:
        if isinstance(first, np.ndarray):
            backend = 'numpy'
        elif hasattr(first, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected NumPy or CuPy arrays')
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    reg = _registration(OP)
    options = reg.implementations(backend)
    key = reg.defaults[backend] if implementation == 'default' else implementation
    if key not in options:
        raise ValueError('unsupported implementation')
    threads = _threads(reg, key) if backend == 'cuda' else 256
    if backend == 'numpy':
        xp = np
        device = None
    else:
        import cupy as xp
        device = xp.cuda.Device().id
    return backend, key, threads, xp, device


def _check_arrays(items, xp, device):
    for a in items:
        if not isinstance(a, xp.ndarray):
            raise TypeError('expected arrays on the selected backend')
        if not a.flags.c_contiguous:
            raise ValueError('expected C-contiguous arrays')
        ptr = a.ctypes.data if xp is np else a.data.ptr
        if ptr % a.itemsize:
            raise ValueError('unaligned array')
        if device is not None and a.device.id != device:
            raise ValueError('array resides on a different CUDA device')


def _grid(count, threads):
    blocks = (int(count) + threads - 1) // threads
    if blocks < 1 or blocks > 2**31 - 1:
        raise ValueError('invalid launch size')
    return blocks


_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_GRAD = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _centroid_basis():
    w = np.empty((6, 3), dtype=np.float64)
    for e, (a, b) in enumerate(_EDGES):
        w[e] = 0.25 * (_GRAD[b] - _GRAD[a])
    return w


def _numpy(a, dofs, jacobian):
    coeff = a.astype(np.float64, copy=False)[dofs]
    s = _centroid_basis().T @ coeff
    jac = jacobian.astype(np.float64, copy=False)
    a00, a01, a02 = jac[0, 0], jac[0, 1], jac[0, 2]
    a10, a11, a12 = jac[1, 0], jac[1, 1], jac[1, 2]
    a20, a21, a22 = jac[2, 0], jac[2, 1], jac[2, 2]
    det = (a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20)
           + a02 * (a10 * a21 - a11 * a20))
    b = np.empty((3, 3, jac.shape[2]), dtype=np.float64)
    b[0, 0] = (a11 * a22 - a12 * a21) / det
    b[0, 1] = (a02 * a21 - a01 * a22) / det
    b[0, 2] = (a01 * a12 - a02 * a11) / det
    b[1, 0] = (a12 * a20 - a10 * a22) / det
    b[1, 1] = (a00 * a22 - a02 * a20) / det
    b[1, 2] = (a02 * a10 - a00 * a12) / det
    b[2, 0] = (a10 * a21 - a11 * a20) / det
    b[2, 1] = (a01 * a20 - a00 * a21) / det
    b[2, 2] = (a00 * a11 - a01 * a10) / det
    out = np.einsum('jin,jn->in', b, s)
    return np.ascontiguousarray(out, dtype=a.dtype)


def _validate_domain(a, dofs, jacobian, xp):
    if a.ndim != 1 or a.shape[0] < 1:
        raise ValueError('a must be a non-empty 1D vector')
    if jacobian.ndim != 3 or jacobian.shape[0] != 3 or jacobian.shape[1] != 3 or jacobian.shape[2] < 1:
        raise ValueError('jacobian must have shape (3, 3, M) with M >= 1')
    m = int(jacobian.shape[2])
    if dofs.ndim != 2 or dofs.shape[0] != 6 or dofs.shape[1] != m:
        raise ValueError('dofs must have shape (6, M) matching jacobian (3, 3, M)')
    n = int(a.shape[0])
    if a.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('a must be float32 or float64')
    if jacobian.dtype != a.dtype:
        raise TypeError('jacobian must have the same dtype as a')
    if dofs.dtype != np.int64:
        raise TypeError('dofs must be int64')
    if not bool(xp.all(xp.isfinite(a))) or not bool(xp.all(xp.isfinite(jacobian))):
        raise ValueError('a and jacobian must be finite')
    if int(xp.min(dofs)) < 0 or int(xp.max(dofs)) >= n:
        raise ValueError('dofs contain out-of-range global indices')
    for i in range(6):
        for j in range(i + 1, 6):
            if bool(xp.any(dofs[i] == dofs[j])):
                raise ValueError('six edge dofs within one element must be distinct')
    # Validate in input precision: the CUDA kernel forms det and 1/det in R.
    j = jacobian
    det = (j[0, 0] * (j[1, 1] * j[2, 2] - j[1, 2] * j[2, 1])
           - j[0, 1] * (j[1, 0] * j[2, 2] - j[1, 2] * j[2, 0])
           + j[0, 2] * (j[1, 0] * j[2, 1] - j[1, 1] * j[2, 0]))
    det_min = float(xp.finfo(det.dtype).tiny)
    if (not bool(xp.all(xp.isfinite(det))) or
            not bool(xp.all(det > 0)) or
            not bool(xp.all(det >= det_min))):
        raise ValueError('jacobian determinant must be positive and finite')
    return n, m


def fem_field_recovery(a, dofs, jacobian, *, backend=None, implementation='default'):
    """Recover physical electric field (3, M) at element centroids in V/m."""
    backend, _key, threads, xp, device = _resolve(backend, implementation, a)
    _check_arrays((a, dofs, jacobian), xp, device)
    _n, m = _validate_domain(a, dofs, jacobian, xp)
    if backend == 'numpy':
        return _numpy(a, dofs, jacobian)
    out = xp.empty((3, m), dtype=a.dtype)
    precision = 'float' if a.dtype == np.dtype('float32') else 'double'
    kernel = _kernel('fem', NAME, precision, '')
    kernel((_grid(m, threads),), (threads,),
           (a, dofs, jacobian, out, np.int64(m)))
    return out
