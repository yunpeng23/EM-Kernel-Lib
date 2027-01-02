import numpy as np

from .._basic import _kernel, _registration

NAME = 'fem_global_assembly'
OP = 'fem.' + NAME
_FLOAT_DTYPES = (np.dtype('float32'), np.dtype('float64'))
_DEFAULTS = {'cuda': 'cuda_b256', 'numpy': 'numpy_roll'}
_BLOCKS = {'cuda_b256': (256, 1, '')}
_FALLBACK = {
    'cuda': {'cuda_b256': '256 threads per block'},
    'numpy': {'numpy_roll': 'vectorized NumPy'},
}


def _resolve(first, backend, implementation):
    if backend is None:
        if isinstance(first, np.ndarray):
            backend = 'numpy'
        elif hasattr(first, '__cuda_array_interface__'):
            backend = 'cuda'
        else:
            raise TypeError('expected NumPy or CuPy arrays')
    if backend not in ('numpy', 'cuda'):
        raise ValueError('unknown backend')
    try:
        reg = _registration(OP)
    except (ImportError, ModuleNotFoundError, ValueError):
        reg = None
    if reg is None:
        defaults = _DEFAULTS
        options = _FALLBACK[backend]
        blocks = _BLOCKS
    else:
        defaults = reg.defaults
        options = reg.implementations(backend)
        blocks = getattr(reg, 'blocks', _BLOCKS)
    key = defaults[backend] if implementation == 'default' else implementation
    if not isinstance(key, str) or key not in options:
        raise ValueError('unknown implementation')
    block = blocks.get(key, (256, 1, '')) if isinstance(blocks, dict) else (256, 1, '')
    variant = ''
    if isinstance(block, dict):
        threads = int(block.get('threads', block.get('block', 256)))
        variant = str(block.get('variant', ''))
    elif isinstance(block, (tuple, list)):
        threads = int(block[0])
        if len(block) > 2:
            variant = str(block[2])
    else:
        threads = int(block)
    if threads <= 0:
        raise ValueError('invalid block size')
    if backend == 'cuda':
        import cupy as xp
        device = xp.cuda.Device().id
    else:
        xp = np
        device = None
    return backend, key, xp, device, threads, variant


def _check_array(a, name, dtype, ndim, xp, device):
    if not isinstance(a, xp.ndarray):
        raise TypeError(name + ' must be an array on the selected backend')
    if a.dtype != np.dtype(dtype):
        raise TypeError(name + ' has an unsupported dtype')
    if a.ndim != ndim:
        raise ValueError(name + ' has an invalid rank')
    if not a.flags.c_contiguous:
        raise ValueError(name + ' must be C-contiguous')
    ptr = a.ctypes.data if xp is np else a.data.ptr
    if ptr % a.itemsize:
        raise ValueError(name + ' must be aligned')
    if device is not None and a.device.id != device:
        raise ValueError(name + ' is on a different CUDA device')


def _precision(dtype):
    return 'float' if dtype == np.dtype('float32') else 'double'


def _check_dofs_host(dofs, n):
    if dofs.size == 0:
        raise ValueError('dofs must not be empty')
    if int(dofs.min()) < 0 or int(dofs.max()) >= n:
        raise ValueError('dofs entries must lie in [0, N)')
    ordered = np.sort(dofs, axis=0)
    if not np.all(ordered[1:] != ordered[:-1]):
        raise ValueError('dofs within each element must be distinct')


def _numpy(local, dofs, row_ptr, col_idx):
    nnz = col_idx.shape[0]
    n = row_ptr.shape[0] - 1
    out = np.zeros(nnz, dtype=local.dtype)
    if nnz == 0:
        return out
    starts = row_ptr[:-1]
    ends = row_ptr[1:]
    for i in range(6):
        for j in range(6):
            r = dofs[i]
            c = dofs[j]
            row_start = starts[r]
            row_end = ends[r]
            lo = row_start.astype(np.int64, copy=True)
            hi = row_end.astype(np.int64, copy=True)
            active = lo < hi
            while np.any(active):
                mid = (lo + hi) // 2
                mid_safe = np.clip(mid, 0, nnz - 1)
                value = col_idx[mid_safe]
                go_right = active & (value < c)
                go_left = active & (value >= c)
                lo = np.where(go_right, mid + 1, lo)
                hi = np.where(go_left, mid, hi)
                active = lo < hi
            pos = np.clip(lo, 0, nnz - 1)
            found = ((lo >= row_start) & (lo < row_end) &
                     (lo >= 0) & (lo < nnz) & (col_idx[pos] == c))
            np.add.at(out, pos[found], local[i, j][found])
    return np.ascontiguousarray(out, dtype=local.dtype)


def _validate_values(local, dofs, row_ptr, col_idx, n, nnz):
    if not bool(np.isfinite(local).all()):
        raise ValueError('local must contain only finite values')
    if int(row_ptr[0]) != 0 or int(row_ptr[-1]) != nnz:
        raise ValueError('row_ptr endpoints do not match the CSR pattern')
    if not bool(np.all(row_ptr[1:] >= row_ptr[:-1])):
        raise ValueError('row_ptr must be non-decreasing')
    _check_dofs_host(dofs, n)
    if nnz:
        if int(col_idx.min()) < 0 or int(col_idx.max()) >= n:
            raise ValueError('col_idx entries must lie in [0, N)')
        lengths = row_ptr[1:] - row_ptr[:-1]
        row_of = np.repeat(np.arange(n, dtype=np.int64), lengths)
        ok = (col_idx[1:] > col_idx[:-1]) | (row_of[1:] != row_of[:-1])
        if not bool(np.all(ok)):
            raise ValueError('col_idx must be strictly increasing within each row')


def _validate_cuda(local, dofs, row_ptr, col_idx, n, nnz, xp):
    """Validate the full input contract on device; only an error bitmask reaches the host."""
    ordered = xp.sort(dofs, axis=0)
    checks = [
        ('local must contain only finite values',
         xp.any(~xp.isfinite(local))),
        ('row_ptr endpoints do not match the CSR pattern',
         (row_ptr[0] != 0) | (row_ptr[-1] != nnz)),
        ('row_ptr must be non-decreasing',
         xp.any(row_ptr[1:] < row_ptr[:-1])),
        ('dofs entries must lie in [0, N)',
         xp.any((dofs < 0) | (dofs >= n))),
        ('dofs within each element must be distinct',
         xp.any(ordered[1:] == ordered[:-1])),
    ]
    if nnz:
        starts = row_ptr[:-1]
        safe_starts = xp.where((starts >= 0) & (starts < nnz), starts, nnz)
        is_start = xp.zeros((nnz + 1,), dtype=np.bool_)
        is_start[safe_starts] = True
        is_start = is_start[:nnz]
        ordered_cols = is_start[1:] | (col_idx[1:] > col_idx[:-1])
        checks.extend([
            ('col_idx entries must lie in [0, N)',
             xp.any((col_idx < 0) | (col_idx >= n))),
            ('col_idx must be strictly increasing within each row',
             xp.any(~ordered_cols)),
        ])
    code = xp.zeros((), dtype=np.int32)
    for bit, (_, bad) in enumerate(checks):
        code = code + bad.astype(np.int32) * (1 << bit)
    mask = int(code.get())
    if mask:
        for bit, (message, _) in enumerate(checks):
            if mask & (1 << bit):
                raise ValueError(message)


def fem_global_assembly(local, dofs, row_ptr, col_idx, *,
                       backend=None, implementation='default'):
    """Scatter local (6,6,M) 6-DOF element matrices into a given CSR data array."""
    backend, implementation, xp, device, threads, variant = _resolve(
        local, backend, implementation)
    dtype = getattr(local, 'dtype', None)
    if dtype not in _FLOAT_DTYPES:
        raise TypeError('local must have dtype float32 or float64')
    _check_array(local, 'local', dtype, 3, xp, device)
    _check_array(dofs, 'dofs', np.int64, 2, xp, device)
    _check_array(row_ptr, 'row_ptr', np.int64, 1, xp, device)
    _check_array(col_idx, 'col_idx', np.int64, 1, xp, device)

    m = local.shape[2]
    if m < 1 or local.shape[:2] != (6, 6):
        raise ValueError('local must have shape (6, 6, M) with M >= 1')
    if dofs.shape != (6, m):
        raise ValueError('dofs must have shape (6, M)')
    if row_ptr.shape[0] < 2:
        raise ValueError('row_ptr must have shape (N+1,) with N >= 1')
    n = row_ptr.shape[0] - 1
    nnz = col_idx.shape[0]
    if backend == 'numpy':
        _validate_values(local, dofs, row_ptr, col_idx, n, nnz)
        return _numpy(local, dofs, row_ptr, col_idx)

    _validate_cuda(local, dofs, row_ptr, col_idx, n, nnz, xp)
    out = xp.zeros((nnz,), dtype=local.dtype)
    total = 36 * m
    grid = (total + threads - 1) // threads
    if grid > 2**31 - 1:
        raise ValueError('launch too large')
    kernel = _kernel('fem', NAME, _precision(dtype), variant)
    kernel((grid,), (threads,), (
        local, dofs, row_ptr, col_idx, out,
        np.int64(m), np.int64(n), np.int64(nnz)))
    return out
