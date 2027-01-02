"""Deterministic workload cases for postprocess.near_to_far_field."""
import numpy as np

CASES = [(512, 128), (2048, 512), (8192, 2048)]
DTYPES = ('float32', 'float64')
PARAMS = {'k': 6.283185307179586, 'eta': 376.73031346177066}
SMALL = [(1, 1), (3, 5), (17, 19)]


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    if isinstance(shape, int):
        raise ValueError('expected (M, K) shape tuple')
    shape = tuple(int(n) for n in shape)
    if len(shape) != 2 or any(n < 1 for n in shape):
        raise ValueError('expected positive (M, K) shape')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    merged = dict(PARAMS)
    if params is not None:
        if not isinstance(params, dict):
            raise TypeError('params must be a dict')
        merged.update(params)
    merged = {key: float(value) for key, value in merged.items()}

    m_count, k_count = shape
    real_dtype = dtype
    rng = np.random.default_rng(seed)

    unit = rng.standard_normal((3, m_count))
    unit /= np.sqrt((unit * unit).sum(axis=0, keepdims=True))
    radius = 0.3
    position = np.ascontiguousarray(radius * unit, dtype=real_dtype)
    normal = np.ascontiguousarray(unit, dtype=real_dtype)
    weight = rng.uniform(0.5, 1.5, m_count).astype(real_dtype)

    e_re = rng.standard_normal((3, m_count)).astype(real_dtype)
    e_im = rng.standard_normal((3, m_count)).astype(real_dtype)
    h_re = rng.standard_normal((3, m_count)).astype(real_dtype)
    h_im = rng.standard_normal((3, m_count)).astype(real_dtype)
    # Project both real and imaginary planes tangentially along normal.
    en_re = (e_re[0] * normal[0] + e_re[1] * normal[1] + e_re[2] * normal[2])[None, :] * normal
    en_im = (e_im[0] * normal[0] + e_im[1] * normal[1] + e_im[2] * normal[2])[None, :] * normal
    hn_re = (h_re[0] * normal[0] + h_re[1] * normal[1] + h_re[2] * normal[2])[None, :] * normal
    hn_im = (h_im[0] * normal[0] + h_im[1] * normal[1] + h_im[2] * normal[2])[None, :] * normal
    e_re = np.ascontiguousarray(e_re - en_re, dtype=real_dtype)
    e_im = np.ascontiguousarray(e_im - en_im, dtype=real_dtype)
    h_re = np.ascontiguousarray(h_re - hn_re, dtype=real_dtype)
    h_im = np.ascontiguousarray(h_im - hn_im, dtype=real_dtype)
    e = np.ascontiguousarray(np.stack((e_re, e_im), axis=0), dtype=real_dtype)
    h = np.ascontiguousarray(np.stack((h_re, h_im), axis=0), dtype=real_dtype)

    theta = rng.uniform(0.0, np.pi, k_count).astype(real_dtype)
    phi = rng.uniform(-np.pi, np.pi, k_count).astype(real_dtype)
    arrays = {
        'e': e,
        'h': h,
        'position': position,
        'normal': normal,
        'weight': weight,
        'theta': theta,
        'phi': phi,
    }
    name = str(shape) + '/' + dtype.name + '/seed=' + str(seed)
    return Case(name, arrays, merged)
