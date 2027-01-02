import numpy as np

OP = 'fem.fem_matrix_free_apply'
CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (7,), (257,)]


def _check_args(shape, dtype, params):
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict or None')
    merged = dict(PARAMS)
    if params:
        merged.update(params)
    if merged:
        raise ValueError('fem_matrix_free_apply takes no host parameters')
    shape = tuple(int(v) for v in shape)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected a one-dimensional spatial shape (M,) with M >= 1')
    dt = np.dtype(dtype)
    if dt.name not in DTYPES:
        raise ValueError('expected float32 or float64')
    return shape, dt


KEYS = ('local', 'dofs', 'x')


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    shape, dt = _check_args(shape, dtype, params)
    m = shape[0]
    n = max(m, 6)
    rng = np.random.default_rng(seed)
    idx = np.arange(m, dtype=np.int64)
    dofs = np.ascontiguousarray(
        (idx[None, :] + np.arange(6, dtype=np.int64)[:, None]) % n, dtype=np.int64)
    local = np.ascontiguousarray(rng.standard_normal((6, 6, m)), dtype=dt)
    x = np.ascontiguousarray(rng.standard_normal((n,)), dtype=dt)
    arrays = {'local': local, 'dofs': dofs, 'x': x}
    return Case(str(shape) + '/' + dt.name + '/seed=' + str(seed), arrays, {})
