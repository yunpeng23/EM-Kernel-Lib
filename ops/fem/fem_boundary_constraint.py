"""Essential boundary DOF value replacement on a global vector (fem_boundary_constraint)."""
import numpy as np

from .._basic import _kernel, _registration

OP = 'fem.fem_boundary_constraint'
NAME = 'fem_boundary_constraint'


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


def fem_boundary_constraint(x, constrained_dofs, values, *,
                            backend=None, implementation='default'):
    """Return an independent copy of x with constrained entries set to values."""
    backend, _key, threads, xp, device = _resolve(backend, implementation, x)
    _check_arrays((x, constrained_dofs, values), xp, device)
    if x.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('x must be float32 or float64')
    if values.dtype != x.dtype:
        raise TypeError('values must have the same dtype as x')
    if constrained_dofs.dtype != np.int64:
        raise TypeError('constrained_dofs must be int64')
    if x.ndim != 1 or x.shape[0] < 1:
        raise ValueError('x must be a non-empty 1D vector')
    if constrained_dofs.ndim != 1 or values.ndim != 1:
        raise ValueError('constrained_dofs and values must be 1D')
    n = int(x.shape[0])
    k = int(constrained_dofs.shape[0])
    if int(values.shape[0]) != k or k > n:
        raise ValueError('incompatible constraint count')
    if not bool(xp.all(xp.isfinite(x))) or not bool(xp.all(xp.isfinite(values))):
        raise ValueError('x and values must be finite')
    if k:
        if int(xp.min(constrained_dofs)) < 0 or int(xp.max(constrained_dofs)) >= n:
            raise ValueError('constrained dof out of range')
        if int(xp.unique(constrained_dofs).size) != k:
            raise ValueError('constrained_dofs must not contain duplicates')

    if backend == 'numpy':
        out = np.array(x, dtype=x.dtype, order='C', copy=True)
        if k:
            out[constrained_dofs] = values
        return out

    out = xp.empty((n,), dtype=x.dtype)
    precision = 'float' if x.dtype == np.dtype('float32') else 'double'
    kernel = _kernel('fem', NAME, precision, '')
    kernel((_grid(n, threads),), (threads,),
           (x, constrained_dofs, values, out, np.int64(n), np.int64(k), np.int64(0)))
    if k:
        kernel((_grid(k, threads),), (threads,),
               (x, constrained_dofs, values, out, np.int64(n), np.int64(k), np.int64(1)))
    return out
