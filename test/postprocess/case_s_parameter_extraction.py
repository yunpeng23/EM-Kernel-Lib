"""Deterministic workload cases for postprocess.s_parameter_extraction."""
import numpy as np

CASES = [(2, 256), (4, 1024), (8, 4096)]
DTYPES = ('float32', 'float64')
PARAMS = {'exc': 0}
SMALL = [(1, 1), (1, 17), (3, 33)]


def _pack(values, dtype):
    out = np.empty((2,) + values.shape, dtype=dtype)
    out[0] = values.real
    out[1] = values.imag
    return np.ascontiguousarray(out, dtype=dtype)


def _modes(p_count, m_count, rng):
    """Build complex modes satisfying normalization (+1/-1) and biorthogonality in float64.

    Outgoing mode: e_out = A e^{i phi} sqrt(g) u, h_out = (1/(A W)) e^{i phi} sqrt(g) v,
    where u is unit tangent, v = n x u and W = sum_m w_m g_m. Then e_out x h_out* = (g/W) n
    and h_in = -h_out, e_in = e_out gives cross overlap identically zero.
    """
    n = rng.standard_normal((3, p_count))
    n /= np.sqrt(np.sum(n * n, axis=0, keepdims=True))
    alt = np.broadcast_to(np.array([1.0, 0.0, 0.0])[:, None], (3, p_count)).copy()
    alt[:, np.abs(n[0]) > 0.9] = np.array([0.0, 1.0, 0.0])[:, None]
    u = alt - np.sum(alt * n, axis=0, keepdims=True) * n
    u /= np.sqrt(np.sum(u * u, axis=0, keepdims=True))
    v = np.cross(n.T, u.T).T  # n x u

    weight = rng.uniform(0.2, 1.5, (p_count, m_count))
    profile = rng.uniform(0.75, 1.25, (p_count, m_count))
    w_norm = np.sum(weight * profile, axis=1)
    amp = rng.uniform(0.8, 1.6, p_count)
    phase = rng.uniform(-np.pi, np.pi, p_count)
    common = np.exp(1j * phase[:, None]) * np.sqrt(profile)
    e_scale = (amp[:, None] * common)[None, :, :]     # (1, P, M)
    h_scale = ((1.0 / (amp * w_norm))[:, None] * common)[None, :, :]

    ein = e_scale * u[:, :, None]
    eout = ein.copy()
    hout = h_scale * v[:, :, None]
    hin = -hout
    normal = np.broadcast_to(n[:, :, None], (3, p_count, m_count))
    return normal, weight, ein, hin, eout, hout


def make(shape, dtype, seed, params=None):
    from emkernels.workloads import Case
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    shape = tuple(int(n) for n in shape)
    if len(shape) != 2 or any(n < 1 for n in shape):
        raise ValueError('expected shape (P, M) with P >= 1 and M >= 1')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict')
    merged = dict(PARAMS)
    merged.update(params or {})
    if set(merged) != {'exc'}:
        raise ValueError('only exc parameter is supported')
    exc = merged['exc']
    if isinstance(exc, (bool, np.bool_)) or not isinstance(exc, (int, np.integer)):
        raise TypeError('exc must be an integer')
    exc = int(exc)
    if exc < 0 or exc >= shape[0]:
        raise ValueError('exc out of range')
    merged['exc'] = exc

    p_count, m_count = shape
    rng = np.random.default_rng(seed)
    normal, weight, ein, hin, eout, hout = _modes(p_count, m_count, rng)
    # Well-conditioned synthetic modal amplitudes with |a_q| in [1, 2].
    a = rng.uniform(1.0, 2.0, p_count) * np.exp(1j * rng.uniform(-np.pi, np.pi, p_count))
    b = 0.5 * (rng.standard_normal(p_count) + 1j * rng.standard_normal(p_count))
    e = a[None, :, None] * ein + b[None, :, None] * eout
    h = a[None, :, None] * hin + b[None, :, None] * hout
    arrays = {
        'e': _pack(e, dtype),
        'h': _pack(h, dtype),
        'normal': np.ascontiguousarray(normal, dtype=dtype),
        'weight': np.ascontiguousarray(weight, dtype=dtype),
        'e_in': _pack(ein, dtype),
        'h_in': _pack(hin, dtype),
        'e_out': _pack(eout, dtype),
        'h_out': _pack(hout, dtype),
    }
    return Case(str(shape) + '/' + dtype.name + '/seed=' + str(seed), arrays, merged)
