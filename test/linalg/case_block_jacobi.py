"""Workload generator for linalg.block_jacobi."""
import numpy as np


CASES = [(1024, 4), (16384, 4), (262144, 4)]
DTYPES = ('complex64', 'complex128')
PARAMS = {}
SMALL = [(1, 1), (17, 3), (65, 4)]


def make(shape, dtype, seed, params):
    from emkernels.workloads import Case
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype('complex64'), np.dtype('complex128')):
        raise ValueError('expected complex64 or complex128')
    params = dict(params or {})
    shape = tuple(int(v) for v in shape)
    if len(shape) == 1:
        n = shape[0]
        B = int(params.get('block_size', params.get('B', 4)))
        if n < 1 or B < 1 or n % B:
            raise ValueError('invalid block_jacobi shape')
        nb = n // B
    elif len(shape) == 2:
        nb, B = shape
        if nb < 1 or B < 1:
            raise ValueError('invalid block_jacobi shape')
    elif len(shape) == 3:
        nb, B, B2 = shape
        if B2 != B:
            raise ValueError('inverse blocks must be square')
        if nb < 1 or B < 1:
            raise ValueError('invalid block_jacobi shape')
    else:
        raise ValueError('expected (n,), (nb,B) or (nb,B,B) shape')
    if B > 32:
        raise ValueError('block size exceeds 32')
    rng = np.random.default_rng(seed)
    inv_blocks = (rng.standard_normal((nb, B, B)) +
                  1j * rng.standard_normal((nb, B, B))).astype(dtype)
    x = (rng.standard_normal(nb * B) +
         1j * rng.standard_normal(nb * B)).astype(dtype)
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, {
        'inv_blocks': np.ascontiguousarray(inv_blocks),
        'x': np.ascontiguousarray(x),
    }, {})
