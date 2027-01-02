"""Deterministic well-conditioned two-polarization workloads for geophysics.impedance_tensor."""
import numpy as np

OP = 'geophysics.impedance_tensor'
CASES = [(4096,), (32768,), (262144,)]
DTYPES = ('float32', 'float64')
PARAMS = {}
SMALL = [(1,), (17,), (257,)]


def _complex_uniform(rng, shape):
    return (rng.uniform(-1.0, 1.0, shape) +
            1j * rng.uniform(-1.0, 1.0, shape)).astype(np.complex128)


def _pack_planar(c4, dtype):
    # c4: (4, N) complex128 slots ordered like C-contiguous (pol, comp) axes.
    n = c4.shape[1]
    out = np.empty((2, 2, 2, n), dtype=dtype)
    out[0] = c4.real.reshape(2, 2, n)
    out[1] = c4.imag.reshape(2, 2, n)
    return np.ascontiguousarray(out, dtype=dtype)


def make(shape, dtype, seed, params=None):
    shape = tuple(int(n) for n in shape)
    if len(shape) != 1 or shape[0] < 1:
        raise ValueError('expected one positive spatial dimension (N,)')
    dtype = np.dtype(dtype)
    if dtype.name not in DTYPES:
        raise ValueError('unsupported dtype')
    if params is not None and not isinstance(params, dict):
        raise TypeError('params must be a dict or None')
    merged = dict(PARAMS)
    if params:
        merged.update(params)
    n = shape[0]
    rng = np.random.default_rng(seed)

    # H rows = component x,y, columns = polarization 0,1, made diagonally dominant:
    # Hx^(0), Hy^(1) are strong (~1.4) and Hy^(0), Hx^(1) are weak (~0.3).
    # This keeps |det H| > 1 and condition number modest while retaining nonzero phases.
    h_c = np.empty((4, n), dtype=np.complex128)  # slots (pol, comp): 0=Hx0, 1=Hy0, 2=Hx1, 3=Hy1
    h_c[0] = 1.4 + (rng.uniform(-0.2, 0.2, n) + 1j * rng.uniform(-0.2, 0.2, n))
    h_c[1] = rng.uniform(-0.25, 0.25, n) + 1j * rng.uniform(-0.25, 0.25, n)
    h_c[2] = rng.uniform(-0.25, 0.25, n) + 1j * rng.uniform(-0.25, 0.25, n)
    h_c[3] = -1.3 + (rng.uniform(-0.2, 0.2, n) + 1j * rng.uniform(-0.2, 0.2, n))

    # Target complex Z slots ordered [Zxx, Zxy, Zyx, Zyy] with moderate magnitude.
    z_slots = np.empty((4, n), dtype=np.complex128)
    z_slots[0] = 0.2 + _complex_uniform(rng, (n,)) * 0.6
    z_slots[1] = 1.5 + _complex_uniform(rng, (n,)) * 0.8
    z_slots[2] = -1.5 + _complex_uniform(rng, (n,)) * 0.8
    z_slots[3] = -0.1 + _complex_uniform(rng, (n,)) * 0.6

    # E = Z H per site: columns of E are E for each polarization.
    ex0 = z_slots[0] * h_c[0] + z_slots[1] * h_c[1]
    ey0 = z_slots[2] * h_c[0] + z_slots[3] * h_c[1]
    ex1 = z_slots[0] * h_c[2] + z_slots[1] * h_c[3]
    ey1 = z_slots[2] * h_c[2] + z_slots[3] * h_c[3]
    e_c = np.stack((ex0, ey0, ex1, ey1), axis=0)

    arrays = {'e': _pack_planar(e_c, dtype), 'h': _pack_planar(h_c, dtype)}
    from emkernels.workloads import Case
    return Case(str(shape) + '/' + dtype.name + '/seed=' + str(seed), arrays, merged)
