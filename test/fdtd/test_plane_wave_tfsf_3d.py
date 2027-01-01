"""Independent oracle, discrete/physical checks and entry tests for TFSF step."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.plane_wave_tfsf_3d'
FIELD_KEYS = ('e', 'h', 'epsilon', 'sigma', 'mu')
INCIDENT_KEYS = ('inc_e', 'inc_h')
RANK = ('e', 'h', 'epsilon', 'sigma', 'mu', 'inc_e', 'inc_h')


def _uniform(rng, low, high, shape, dtype):
    value = rng.random(shape, dtype=dtype)
    value *= high - low
    value += low
    return value


def _arrays(shape, dtype, seed):
    """Deterministic synthetic workload: fields/inc in [-1,1], eps/mu in [1,4]."""
    dtype = np.dtype(dtype)
    nx, ny, nz = shape
    dims = (3, nx, ny, nz)
    rng = np.random.default_rng(seed)
    return {
        'e': _uniform(rng, -1.0, 1.0, dims, dtype),
        'h': _uniform(rng, -1.0, 1.0, dims, dtype),
        'epsilon': _uniform(rng, 1.0, 4.0, dims, dtype),
        'sigma': _uniform(rng, 0.0, 0.5, dims, dtype),
        'mu': _uniform(rng, 1.0, 4.0, dims, dtype),
        'inc_e': _uniform(rng, -1.0, 1.0, (nz,), dtype),
        'inc_h': _uniform(rng, -1.0, 1.0, (nz,), dtype),
    }


def _params(nz, k_lo=None, k_hi=None, spacing=(0.7, 1.1, 0.9), dt=0.04):
    if k_lo is None:
        k_lo = 1 if nz >= 3 else 0
    if k_hi is None:
        k_hi = nz - 2 if nz >= 3 else nz - 1
    return {'spacing': tuple(spacing), 'dt': dt,
            'k_lo': int(k_lo), 'k_hi': int(k_hi)}


def _shift_plus(a, axis):
    """Independent periodic forward shift: result[q] = a[q + e_axis]."""
    x = np.moveaxis(a, axis, 0)
    if x.shape[0] == 1:
        return np.moveaxis(x.copy(), 0, axis)
    return np.moveaxis(np.concatenate((x[1:], x[:1]), axis=0), 0, axis)


def _shift_minus(a, axis):
    """Independent periodic backward shift: result[q] = a[q - e_axis]."""
    x = np.moveaxis(a, axis, 0)
    if x.shape[0] == 1:
        return np.moveaxis(x.copy(), 0, axis)
    return np.moveaxis(np.concatenate((x[-1:], x[:-1]), axis=0), 0, axis)


def cpu_reference(arrays, params):
    """Independent float64 slice reference for the v1 TFSF step.

    Uses explicit concatenate shifts rather than np.roll and never calls the
    candidate kernels.  Returns the result cast to the input array dtype.
    """
    dtype = arrays['e'].dtype
    e = np.asarray(arrays['e'], dtype=np.float64)
    h = np.asarray(arrays['h'], dtype=np.float64)
    epsilon = np.asarray(arrays['epsilon'], dtype=np.float64)
    sigma = np.asarray(arrays['sigma'], dtype=np.float64)
    mu = np.asarray(arrays['mu'], dtype=np.float64)
    inc_e = np.asarray(arrays['inc_e'], dtype=np.float64).reshape(-1)
    inc_h = np.asarray(arrays['inc_h'], dtype=np.float64).reshape(-1)
    dx, dy, dz = (float(v) for v in params['spacing'])
    dt = float(params['dt'])
    k_lo, k_hi = int(params['k_lo']), int(params['k_hi'])

    nz = e.shape[3]
    k = np.arange(nz)
    t = np.where((k >= k_lo) & (k <= k_hi), 1.0, 0.0)
    t_next = _shift_plus(t, 0)
    t_prev = _shift_minus(t, 0)
    inc_e_next = _shift_plus(inc_e, 0)
    inc_h_prev = _shift_minus(inc_h, 0)
    t_next3 = t_next[None, None, :]
    t_prev3 = t_prev[None, None, :]
    inc_e_next3 = inc_e_next[None, None, :]
    inc_h_prev3 = inc_h_prev[None, None, :]
    t3 = t[None, None, :]

    def fwd(f, axis, step):
        return (_shift_plus(f, axis) - f) / step

    def bwd(f, axis, step):
        return (f - _shift_minus(f, axis)) / step

    ex, ey, ez = e[0], e[1], e[2]
    hx, hy, hz = h[0], h[1], h[2]
    mux, muy, muz = mu[0], mu[1], mu[2]

    tilde_ex_zp = _shift_plus(ex, 2) + (t3 - t_next3) * inc_e_next3
    hx_new = hx - dt * (fwd(ez, 1, dy) - fwd(ey, 2, dz)) / mux
    hy_new = hy - dt * ((tilde_ex_zp - ex) / dz - fwd(ez, 0, dx)) / muy
    hz_new = hz - dt * (fwd(ey, 0, dx) - fwd(ex, 1, dy)) / muz

    hat_hy_zm = _shift_minus(hy_new, 2) + (t3 - t_prev3) * inc_h_prev3
    curl_x = (hat_hy_zm - hy_new) / dz + bwd(hz_new, 1, dy)
    curl_y = bwd(hx_new, 2, dz) - bwd(hz_new, 0, dx)
    curl_z = bwd(hy_new, 0, dx) - bwd(hx_new, 1, dy)

    epsx, epsy, epsz = epsilon[0], epsilon[1], epsilon[2]
    sigx, sigy, sigz = sigma[0], sigma[1], sigma[2]
    lx = sigx * (dt * 0.5)
    ly = sigy * (dt * 0.5)
    lz = sigz * (dt * 0.5)
    ex_new = ((epsx - lx) * ex + dt * curl_x) / (epsx + lx)
    ey_new = ((epsy - ly) * ey + dt * curl_y) / (epsy + ly)
    ez_new = ((epsz - lz) * ez + dt * curl_z) / (epsz + lz)

    out = np.empty((6,) + e.shape[1:], dtype=dtype)
    out[0] = ex_new
    out[1] = ey_new
    out[2] = ez_new
    out[3] = hx_new
    out[4] = hy_new
    out[5] = hz_new
    return out


def _tolerance(array):
    return 3e-5 if np.asarray(array).dtype == np.float32 else 2e-12


def _assert_close(test, actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    tol = _tolerance(actual)
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _incident_wave(nz, dt, dz, eps0, mu0):
    idx = np.arange(nz, dtype=np.float64)
    phase = 2.0 * np.pi * idx / max(nz, 2)
    e_now = 0.8 * np.sin(phase + 0.3) + 0.25 * np.cos(2.0 * phase - 0.4)
    h_prev = 0.15 * np.sin(phase + 1.1) - 0.05 * np.cos(phase - 0.2)
    # Independent 1D Yee step in the uniform background (sigma = 0).
    h_new = h_prev - (dt / mu0) * (_shift_plus(e_now, 0) - e_now) / dz
    e_new = e_now - (dt / eps0) * (h_new - _shift_minus(h_new, 0)) / dz
    return e_now, h_prev, h_new, e_new


def _incident_case(shape, dtype, k_lo, k_hi, d=0.9, dt=0.04,
                   eps0=2.0, mu0=1.5):
    dtype = np.dtype(dtype)
    nx, ny, nz = shape
    e_now, h_prev, h_new, e_new = _incident_wave(nz, dt, d, eps0, mu0)
    idx = np.arange(nz)
    t = np.where((idx >= k_lo) & (idx <= k_hi), 1.0, 0.0)
    t3 = t[None, None, :]
    e = np.zeros((3, nx, ny, nz), dtype=np.float64)
    h = np.zeros_like(e)
    e[0] = t3 * e_now[None, None, :]
    h[1] = t3 * h_prev[None, None, :]
    arrays = {
        'e': e.astype(dtype),
        'h': h.astype(dtype),
        'epsilon': np.full((3, nx, ny, nz), eps0, dtype=dtype),
        'sigma': np.zeros((3, nx, ny, nz), dtype=dtype),
        'mu': np.full((3, nx, ny, nz), mu0, dtype=dtype),
        'inc_e': e_now.astype(dtype),
        'inc_h': h_new.astype(dtype),
    }
    for key, value in arrays.items():
        arrays[key] = np.ascontiguousarray(value, dtype=dtype)
    params = {'spacing': (0.7, 1.1, d), 'dt': dt,
              'k_lo': int(k_lo), 'k_hi': int(k_hi)}
    expected = np.zeros((6, nx, ny, nz), dtype=np.float64)
    expected[0] = t3 * e_new[None, None, :]
    expected[4] = t3 * h_new[None, None, :]
    return arrays, params, np.ascontiguousarray(expected, dtype=dtype)


def _sequential_yee(arrays, params):
    from emkernels.registry import get_operator
    mag = get_operator('fdtd.yee_magnetic_field_update_3d', 'numpy')
    elc = get_operator('fdtd.yee_electric_field_update_3d', 'numpy')
    h_new = mag(e=arrays['e'], h=arrays['h'], mu=arrays['mu'],
                spacing=params['spacing'], dt=params['dt'])
    e_new = elc(e=arrays['e'], h=h_new, epsilon=arrays['epsilon'],
                sigma=arrays['sigma'], spacing=params['spacing'],
                dt=params['dt'])
    return np.ascontiguousarray(
        np.concatenate((e_new, h_new), axis=0).astype(arrays['e'].dtype))


def _constant_loss_arrays(shape, dtype, seed):
    dtype = np.dtype(dtype)
    nx, ny, nz = shape
    rng = np.random.default_rng(seed)
    dims = (3, nx, ny, nz)
    ev = np.array([1.5, -0.75, 2.25], dtype=np.float64).reshape(3, 1, 1, 1)
    hv = np.array([0.5, -1.25, 0.25], dtype=np.float64).reshape(3, 1, 1, 1)
    return {
        'e': np.ascontiguousarray(np.broadcast_to(ev, dims), dtype=dtype),
        'h': np.ascontiguousarray(np.broadcast_to(hv, dims), dtype=dtype),
        'epsilon': _uniform(rng, 1.0, 4.0, dims, dtype),
        'sigma': _uniform(rng, 0.0, 0.5, dims, dtype),
        'mu': _uniform(rng, 1.0, 4.0, dims, dtype),
        'inc_e': np.zeros((nz,), dtype=dtype),
        'inc_h': np.zeros((nz,), dtype=dtype),
    }


def _constant_loss_expected(arrays, params, dtype):
    e = arrays['e'].astype(np.float64)
    h = arrays['h'].astype(np.float64)
    eps = arrays['epsilon'].astype(np.float64)
    sig = arrays['sigma'].astype(np.float64)
    loss = sig * (float(params['dt']) * 0.5)
    out = np.zeros((6,) + e.shape[1:], dtype=np.float64)
    out[:3] = ((eps - loss) * e) / (eps + loss)
    out[3:] = h
    return np.ascontiguousarray(out, dtype=dtype)


def _hand_case(dtype):
    dtype = np.dtype(dtype)
    shape = (2, 2, 3)
    e = np.zeros((3,) + shape, dtype=dtype)
    h = np.zeros_like(e)
    arrays = {
        'e': e,
        'h': h,
        'epsilon': np.ones_like(e),
        'sigma': np.zeros_like(e),
        'mu': np.ones_like(e),
        'inc_e': np.array([0.5, -2.0, 3.0], dtype=dtype),
        'inc_h': np.array([7.0, 11.0, -13.0], dtype=dtype),
    }
    params = {'spacing': (1.0, 1.0, 1.0), 'dt': 1.0,
              'k_lo': 1, 'k_hi': 1}
    ex_profile = np.array([2.0, 8.0, -14.0], dtype=dtype)
    hy_profile = np.array([-2.0, -3.0, 0.0], dtype=dtype)
    expected = np.zeros((6,) + shape, dtype=dtype)
    expected[0] = ex_profile[None, None, :]
    expected[4] = hy_profile[None, None, :]
    return arrays, params, expected


def physical_checks():
    """Analytic and degenerate checks independent of the CPU oracle."""
    for dtype in (np.float32, np.float64):
        dtype = np.dtype(dtype)
        tag = dtype.name
        for name, shape, k_lo, k_hi in (
            ('slab', (4, 3, 5), 1, 3),
            ('one-sided-low', (2, 1, 5), 0, 3),
            ('one-sided-high', (1, 2, 5), 1, 4),
            ('single-plane', (3, 2, 4), 2, 2),
            ('full-board', (2, 2, 4), 0, 3),
        ):
            arrays, params, expected = _incident_case(shape, dtype, k_lo, k_hi)
            yield (Case(f'tfsf-pure-incident-{name}-{tag}', arrays, params),
                   expected)

        arrays = _arrays((4, 5, 6), dtype, 4100)
        params = _params(6, k_lo=1, k_hi=4)
        arrays['inc_e'].fill(0)
        arrays['inc_h'].fill(0)
        yield (Case(f'tfsf-zero-incident-{tag}', arrays, params),
               _sequential_yee(arrays, params))

        arrays = _arrays((3, 4, 5), dtype, 4200)
        params = _params(5, k_lo=0, k_hi=4)
        yield (Case(f'tfsf-full-board-ignores-incident-{tag}', arrays, params),
               _sequential_yee(arrays, params))

        arrays = _constant_loss_arrays((2, 3, 4), dtype, 4300)
        params = _params(4, k_lo=1, k_hi=2)
        yield (Case(f'tfsf-constant-trapezoid-{tag}', arrays, params),
               _constant_loss_expected(arrays, params, dtype))

        arrays, params, expected = _hand_case(dtype)
        yield Case(f'tfsf-hand-example-{tag}', arrays, params), expected


def _old_h_electric_output(arrays, params):
    """Wrong sequential order used as a sync counterexample: E reads old H."""
    dtype = arrays['e'].dtype
    e = arrays['e'].astype(np.float64)
    h = arrays['h'].astype(np.float64)
    epsilon = arrays['epsilon'].astype(np.float64)
    sigma = arrays['sigma'].astype(np.float64)
    mu = arrays['mu'].astype(np.float64)
    inc_e = arrays['inc_e'].astype(np.float64)
    inc_h = arrays['inc_h'].astype(np.float64)
    dx, dy, dz = (float(v) for v in params['spacing'])
    dt = float(params['dt'])
    k_lo, k_hi = int(params['k_lo']), int(params['k_hi'])
    nz = e.shape[3]
    k = np.arange(nz)
    t = np.where((k >= k_lo) & (k <= k_hi), 1.0, 0.0)
    t_next = _shift_plus(t, 0)
    t_prev = _shift_minus(t, 0)
    inc_e_next = _shift_plus(inc_e, 0)
    inc_h_prev = _shift_minus(inc_h, 0)
    t3 = t[None, None, :]
    t_next3 = t_next[None, None, :]
    t_prev3 = t_prev[None, None, :]
    inc_e_next3 = inc_e_next[None, None, :]
    inc_h_prev3 = inc_h_prev[None, None, :]

    def fwd(f, axis, step):
        return (_shift_plus(f, axis) - f) / step

    def bwd(f, axis, step):
        return (f - _shift_minus(f, axis)) / step

    ex, ey, ez = e[0], e[1], e[2]
    hx, hy, hz = h[0], h[1], h[2]
    tilde_ex_zp = _shift_plus(ex, 2) + (t3 - t_next3) * inc_e_next3
    hx_new = hx - dt * (fwd(ez, 1, dy) - fwd(ey, 2, dz)) / mu[0]
    hy_new = hy - dt * ((tilde_ex_zp - ex) / dz - fwd(ez, 0, dx)) / mu[1]
    hz_new = hz - dt * (fwd(ey, 0, dx) - fwd(ex, 1, dy)) / mu[2]
    # Stale: E uses old h fields with the interface correction applied to them.
    hat_old_hy = _shift_minus(hy, 2) + (t3 - t_prev3) * inc_h_prev3
    curl_x = (hat_old_hy - hy) / dz + bwd(hz, 1, dy)
    curl_y = bwd(hx, 2, dz) - bwd(hz, 0, dx)
    curl_z = bwd(hy, 0, dx) - bwd(hx, 1, dy)
    lx = sigma[0] * (dt * 0.5)
    ly = sigma[1] * (dt * 0.5)
    lz = sigma[2] * (dt * 0.5)
    ex_new = ((epsilon[0] - lx) * ex + dt * curl_x) / (epsilon[0] + lx)
    ey_new = ((epsilon[1] - ly) * ey + dt * curl_y) / (epsilon[1] + ly)
    ez_new = ((epsilon[2] - lz) * ez + dt * curl_z) / (epsilon[2] + lz)
    out = np.empty((6,) + e.shape[1:], dtype=dtype)
    out[0], out[1], out[2] = ex_new, ey_new, ez_new
    out[3], out[4], out[5] = hx_new, hy_new, hz_new
    return out


def _unaligned_like(v):
    raw = np.empty(v.nbytes + 1, dtype=np.uint8)
    arr = raw[1:].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr


class OperatorTest(unittest.TestCase):
    def test_physical_checks_numpy(self):
        from emkernels.registry import get_operator
        for implementation in ('default', 'numpy_roll'):
            f = get_operator(OP, 'numpy', implementation)
            for case, expected in physical_checks():
                with self.subTest(route=implementation, case=case.name):
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, expected)

    def test_numpy_oracle_shapes_and_immutability(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        explicit = get_operator(OP, 'numpy', 'numpy_roll')
        shapes = ((1, 1, 1), (1, 1, 2), (1, 2, 3), (3, 1, 5),
                  (5, 7, 2), (4, 3, 5), (17, 19, 23))
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(shapes):
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    arrays = _arrays(shape, dtype, 700 + index)
                    params = _params(shape[2])
                    expected = cpu_reference(arrays, params)
                    before = {k: v.tobytes() for k, v in arrays.items()}
                    out = f(**arrays, **params)
                    _assert_close(self, out, expected)
                    self.assertTrue(out.flags.c_contiguous)
                    for k, v in arrays.items():
                        self.assertEqual(v.tobytes(), before[k])
                        self.assertFalse(np.shares_memory(out, v))
                    out_explicit = explicit(**arrays, **params)
                    _assert_close(self, out_explicit, expected)

    def test_board_variants_and_periodic_wrap(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        variants = (
            ((3, 2, 4), 0, 0),
            ((3, 2, 4), 0, 3),
            ((3, 2, 4), 0, 2),
            ((3, 2, 4), 1, 3),
            ((3, 2, 4), 3, 3),
            ((3, 2, 4), 1, 2),
            ((1, 2, 3), 0, 2),
            ((4, 1, 5), 2, 4),
            ((2, 3, 2), 0, 1),
            ((2, 3, 2), 1, 1),
        )
        for dtype in (np.float32, np.float64):
            for index, (shape, k_lo, k_hi) in enumerate(variants):
                with self.subTest(shape=shape, k=(k_lo, k_hi),
                                  dtype=np.dtype(dtype).name):
                    arrays = _arrays(shape, dtype, 900 + index)
                    params = _params(shape[2], k_lo=k_lo, k_hi=k_hi)
                    out = f(**arrays, **params)
                    _assert_close(self, out, cpu_reference(arrays, params))

    def test_controlled_scattering_leaks_into_scattered_region(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float64, np.float32):
            shape = (5, 4, 7)
            k_lo, k_hi = 2, 4
            arrays, params, pure = _incident_case(shape, dtype, k_lo, k_hi)
            base = f(**arrays, **params)
            _assert_close(self, base, pure)
            outside = np.ones(shape[2], dtype=bool)
            outside[k_lo:k_hi + 1] = False
            self.assertLess(
                float(np.max(np.abs(base[:, :, :, outside]))), 1e-10
                if dtype == np.float64 else 3e-5)
            # Local material contrast strictly inside the total-field slab.
            arrays['epsilon'][0, 2:4, 1:3, k_lo:k_hi + 1] *= 3.5
            arrays['sigma'][0, 2:4, 1:3, k_lo + 1] = 0.3
            expected = cpu_reference(arrays, params)
            out = f(**arrays, **params)
            _assert_close(self, out, expected)
            # The dielectric perturbation changes E only after H is updated.
            # Compare scattered differences after the next H half step.
            self.assertLess(float(np.max(np.abs(out[:, :, :, outside]))), 3e-5)
            changed = dict(arrays, e=out[:3], h=out[3:])
            control = dict(arrays, e=base[:3], h=base[3:])
            delta = f(**changed, **params) - f(**control, **params)
            leaked = float(np.max(np.abs(delta[:, :, :, outside])))
            expected_h = (-params['dt'] / params['spacing'][2]
                          * (out[0, :, :, k_lo] - base[0, :, :, k_lo])
                          / arrays['mu'][1, :, :, k_lo - 1])
            _assert_close(self, delta[4, :, :, k_lo - 1], expected_h)
            self.assertGreater(leaked, 0)
            # A coherent 8x excitation must give an 8x scattered response.
            for case in (changed, control):
                for name in ('e', 'h', 'inc_e', 'inc_h'):
                    case[name] = case[name] * 8
            strong = f(**changed, **params) - f(**control, **params)
            _assert_close(self, strong, 8 * delta)
            self.assertGreater(float(np.max(np.abs(strong[:, :, :, outside]))), 1e-4)

    def test_linearity_and_superposition(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (3, 4, 5)
        params = _params(5, k_lo=1, k_hi=3)
        for dtype in (np.float64, np.float32):
            first = _arrays(shape, dtype, 1201)
            second = _arrays(shape, dtype, 1202)
            for key in ('epsilon', 'sigma', 'mu'):
                second[key] = first[key].copy()
            alpha, beta = 0.75, -1.25
            mixed = {k: first[k].copy() for k in RANK}
            for k in ('e', 'h', 'inc_e', 'inc_h'):
                mixed[k] = (alpha * first[k].astype(np.float64) +
                            beta * second[k].astype(np.float64)).astype(dtype)
            out_a = f(**first, **params)
            out_b = f(**second, **params)
            out_m = f(**mixed, **params)
            expected = (alpha * out_a.astype(np.float64) +
                        beta * out_b.astype(np.float64)).astype(dtype)
            _assert_close(self, out_m, expected)
            _assert_close(self, out_m, cpu_reference(mixed, params))

    def test_sync_sequential_h_then_e_counterexample(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        arrays = _arrays((2, 2, 4), np.float64, 1501)
        params = {'spacing': (1.0, 1.0, 1.0), 'dt': 0.7,
                  'k_lo': 1, 'k_hi': 2}
        expected = cpu_reference(arrays, params)
        out = f(**arrays, **params)
        _assert_close(self, out, expected)
        stale = _old_h_electric_output(arrays, params)
        diff = float(np.max(np.abs(stale[:3] - expected[:3])))
        self.assertGreater(diff, 1e-2)
        # The delivered implementation must agree with the sequential H->E
        # semantics, not with the stale-H result.
        with self.assertRaises(AssertionError):
            np.testing.assert_allclose(out[:3], stale[:3],
                                       rtol=2e-12, atol=2e-12)

    def test_multistep_pure_incident_closure(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float64, np.float32):
            dtype = np.dtype(dtype)
            shape = (3, 2, 5)
            nx, ny, nz = shape
            k_lo, k_hi = 1, 3
            eps0, mu0, d, dt = 2.0, 1.5, 0.9, 0.04
            arrays, params, _ = _incident_case(shape, dtype, k_lo, k_hi,
                                               d=d, dt=dt, eps0=eps0, mu0=mu0)
            idx = np.arange(nz)
            t = np.where((idx >= k_lo) & (idx <= k_hi), 1.0, 0.0)
            e_now, h_prev, h_next, _ = _incident_wave(nz, dt, d, eps0, mu0)
            for step in range(4):
                arrays['e'][0] = np.broadcast_to(
                    (t * e_now)[None, None, :], (nx, ny, nz)).astype(dtype)
                arrays['h'][1] = np.broadcast_to(
                    (t * h_prev)[None, None, :], (nx, ny, nz)).astype(dtype)
                arrays['inc_e'][:] = e_now.astype(dtype)
                arrays['inc_h'][:] = h_next.astype(dtype)
                out = f(**arrays, **params)
                e_next = e_now - (dt / eps0) * (
                    h_next - _shift_minus(h_next, 0)) / d
                expected = np.zeros((6, nx, ny, nz), dtype=np.float64)
                expected[0] = t[None, None, :] * e_next[None, None, :]
                expected[4] = t[None, None, :] * h_next[None, None, :]
                with self.subTest(dtype=dtype.name, step=step):
                    _assert_close(self, out, expected.astype(dtype))
                    self.assertLess(float(np.max(np.abs(out[:, :, :, 0]))), 1e-6)
                e_now = e_next
                h_prev = h_next
                h_next = h_prev - (dt / mu0) * (
                    _shift_plus(e_now, 0) - e_now) / d

    def test_contract_invalid_inputs(self):
        from emkernels.ops.fdtd.plane_wave_tfsf_3d import (
            plane_wave_tfsf_3d as public_call)
        from emkernels.registry import get_operator
        shape = (2, 3, 4)
        nz = shape[2]
        for dtype in (np.float32, np.float64):
            dtype = np.dtype(dtype)
            other = np.float64 if dtype == np.float32 else np.float32
            arrays = _arrays(shape, dtype, 1400)
            params = _params(nz, k_lo=1, k_hi=2)
            f = get_operator(OP, 'numpy')
            expected = cpu_reference(arrays, params)
            _assert_close(self, public_call(**arrays, **params), expected)
            _assert_close(
                self, f(**arrays, **dict(params,
                                         spacing=np.array(params['spacing']))),
                expected)
            _assert_close(
                self, f(**arrays, **dict(params, dt=np.float64(params['dt']))),
                expected)
            _assert_close(
                self, f(**arrays, **dict(params, k_lo=np.int64(1),
                                         k_hi=np.int64(2))), expected)
            before = {k: v.tobytes() for k, v in arrays.items()}

            bad_scalars = [0, -0.1, np.nan, np.inf, -np.inf, True, False,
                           np.bool_(True), '0.04', 1 + 2j, None, 1e-330]
            if dtype == np.float32:
                bad_scalars.append(1e300)
            for bad in bad_scalars:
                with self.subTest(dtype=dtype.name, dt=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, **dict(params, dt=bad))
            for bad_spacing in (
                (), (1.0, 2.0), (1.0, 2.0, 3.0, 4.0), (0.0, 1.0, 1.0),
                (1.0, -1.0, 1.0), (1.0, np.nan, 1.0), (1.0, np.inf, 1.0),
                (1e-330, 1.0, 1.0), 1.0, None, 'x', np.array(1.0),
                (True, 1.0, 1.0), (1.0, 2.0, 1 + 2j),
            ):
                with self.subTest(dtype=dtype.name, spacing=bad_spacing):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, **dict(params, spacing=bad_spacing))
            if dtype == np.float32:
                with self.assertRaises((TypeError, ValueError)):
                    f(**arrays, **dict(params, spacing=(1e300, 1.0, 1.0)))

            for bad_k in (True, False, np.bool_(True), 1.0, np.float64(1.0),
                          '1', None, [1]):
                for key in ('k_lo', 'k_hi'):
                    with self.subTest(dtype=dtype.name, key=key, value=bad_k):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**arrays, **dict(params, **{key: bad_k}))
            for lo, hi in ((-1, 2), (1, nz), (0, nz), (nz, nz), (2, 1),
                           (3, 2)):
                with self.subTest(dtype=dtype.name, k=(lo, hi)):
                    with self.assertRaises(ValueError):
                        f(**arrays, **dict(params, k_lo=lo, k_hi=hi))

            for key in FIELD_KEYS:
                v = arrays[key]
                bad_values = [
                    v.astype(np.int32), v.astype(other), v.astype(np.float16),
                    v.astype(np.complex64), v[:, :, :, ::-1],
                    v.transpose(0, 2, 1, 3), v[:, :, :, :0], v[:1],
                    v[:2], v[None, ...], v.reshape(3, -1),
                    _unaligned_like(v),
                ]
                for bad in bad_values:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=dtype.name, key=key,
                                      kind=str(getattr(bad, 'dtype', None)),
                                      shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified, **params)
            for key in INCIDENT_KEYS:
                v = arrays[key]
                bad_values = [
                    v.astype(np.int32), v.astype(other), v.astype(np.float16),
                    v.astype(np.complex64), v[::-1], v[:-1], v[None, :],
                    v.reshape(1, nz), _unaligned_like(v),
                ]
                for bad in bad_values:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=dtype.name, key=key,
                                      shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified, **params)
            with self.assertRaises(ValueError):
                f(**arrays, **dict(params, backend='not-a-backend'))
            with self.assertRaises(ValueError):
                f(**arrays, **dict(params, implementation='not-an-impl'))
            with self.assertRaises((TypeError, ValueError)):
                public_call(**dict(arrays, e=None), **params, backend='numpy')
            after = {k: v.tobytes() for k, v in arrays.items()}
            self.assertEqual(before, after)

        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-impl')
        with self.assertRaises(ValueError):
            get_operator(OP, 'not-a-backend')

    def test_registry_and_public_binding(self):
        from emkernels import fdtd
        from emkernels.registry import (
            get_operator, list_implementations, list_operators, registration)
        self.assertIn(OP, list_operators('fdtd'))
        reg = registration(OP)
        self.assertEqual(reg.defaults['numpy'], 'numpy_roll')
        self.assertEqual(reg.defaults['cuda'], 'cuda_b256')
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))
        self.assertIs(getattr(fdtd, 'plane_wave_tfsf_3d'), reg.call)
        arrays = _arrays((2, 2, 3), np.float32, 1601)
        params = _params(3)
        out = get_operator(OP, 'numpy')(**arrays, **params)
        _assert_close(self, out, cpu_reference(arrays, params))
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'numpy_roll')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1',
                         'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        shapes = ((1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 3, 4), (17, 19, 23))
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(shapes):
                arrays = _arrays(shape, dtype, 3000 + index)
                params = _params(shape[2])
                expected = cpu_reference(arrays, params)
                stream = cp.cuda.Stream(non_blocking=True)
                explicit = None
                with stream:
                    dev = {k: cp.asarray(v) for k, v in arrays.items()}
                    out = get_operator(OP, 'cuda')(**dev, **params)
                    if index == 0:
                        explicit = get_operator(
                            OP, 'cuda', 'cuda_b256')(**dev, **params)
                stream.synchronize()
                actual = cp.asnumpy(out)
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    _assert_close(self, actual, expected)
                    for k, v in dev.items():
                        np.testing.assert_array_equal(cp.asnumpy(v), arrays[k])
                        self.assertFalse(cp.may_share_memory(out, v))
                    if explicit is not None:
                        _assert_close(self, cp.asnumpy(explicit), expected)
                        self.assertFalse(any(
                            cp.may_share_memory(explicit, v)
                            for v in dev.values()))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1',
                         'requires NVIDIA')
    def test_cuda_real_shapes(self):
        import cupy as cp
        from emkernels.registry import get_operator
        for dtype in (np.float32, np.float64):
            for index, m in enumerate((32, 64, 128)):
                shape = (m, m, m)
                arrays = _arrays(shape, dtype, 20261230 + index)
                params = _params(m, k_lo=1, k_hi=m - 2)
                expected = cpu_reference(arrays, params)
                dev = {k: cp.asarray(v) for k, v in arrays.items()}
                out = get_operator(OP, 'cuda')(**dev, **params)
                cp.cuda.get_current_stream().synchronize()
                with self.subTest(dtype=np.dtype(dtype).name, m=m):
                    _assert_close(self, cp.asnumpy(out), expected)
                del dev, out

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1',
                         'requires NVIDIA')
    def test_cuda_invalid_inputs(self):
        import cupy as cp
        from emkernels.registry import get_operator
        arrays = _arrays((2, 3, 4), np.float32, 3300)
        params = _params(4)
        f = get_operator(OP, 'cuda')
        with self.assertRaises(TypeError):
            f(**arrays, **params)
        dev = {k: cp.asarray(v) for k, v in arrays.items()}
        with self.assertRaises(TypeError):
            get_operator(OP, 'numpy')(**dev, **params)
        for key in FIELD_KEYS:
            modified = dict(dev)
            modified[key] = modified[key][:, :, :, ::-1]
            with self.assertRaises((TypeError, ValueError)):
                f(**modified, **params)
            modified = dict(dev)
            modified[key] = modified[key].astype(cp.float64)
            with self.assertRaises((TypeError, ValueError)):
                f(**modified, **params)
        for key in INCIDENT_KEYS:
            modified = dict(dev)
            modified[key] = modified[key][:-1]
            with self.assertRaises((TypeError, ValueError)):
                f(**modified, **params)


if __name__ == '__main__':
    unittest.main()
