"""Independent sequential double-precision oracle, analytic checks, packing,
synchronisation counterexample and true-entry tests for fdtd.yee_fused_step_3d."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.yee_fused_step_3d'
DT = 0.04
SPACING = (0.7, 1.1, 0.9)


def _arrays(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    return {
        'e': rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype),
        'h': rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype),
        'epsilon': rng.uniform(1.0, 4.0, (3, *shape)).astype(dtype),
        'sigma': rng.uniform(0.0, 0.5, (3, *shape)).astype(dtype),
        'mu': rng.uniform(1.0, 4.0, (3, *shape)).astype(dtype),
    }


def _params():
    return {'spacing': SPACING, 'dt': DT}


def _constant_arrays(shape, dtype, e_values, h_values, eps_values,
                     sigma_values, mu_values):
    def expand(values):
        block = np.asarray(values, dtype=np.float64).reshape(3, 1, 1, 1)
        return np.broadcast_to(block, (3, *shape)).astype(dtype).copy()
    return {
        'e': expand(e_values),
        'h': expand(h_values),
        'epsilon': expand(eps_values),
        'sigma': expand(sigma_values),
        'mu': expand(mu_values),
    }


def cpu_reference(arrays, params):
    """Independent float64 sequential H-then-E reference using slice diffs."""
    dtype = np.dtype(arrays['e'].dtype)
    e = np.asarray(arrays['e'], dtype=np.float64)
    h = np.asarray(arrays['h'], dtype=np.float64)
    epsilon = np.asarray(arrays['epsilon'], dtype=np.float64)
    sigma = np.asarray(arrays['sigma'], dtype=np.float64)
    mu = np.asarray(arrays['mu'], dtype=np.float64)
    dt = float(params['dt'])
    steps = tuple(float(v) for v in params['spacing'])

    def forward(field, axis, step):
        x = np.moveaxis(field, axis, 0)
        diff = np.empty(x.shape, dtype=np.float64)
        if x.shape[0] == 1:
            diff.fill(0.0)
        else:
            np.subtract(x[1:], x[:-1], out=diff[:-1], dtype=np.float64)
            np.subtract(x[0], x[-1], out=diff[-1], dtype=np.float64)
            diff /= step
        return np.moveaxis(diff, 0, axis)

    def backward(field, axis, step):
        x = np.moveaxis(field, axis, 0)
        diff = np.empty(x.shape, dtype=np.float64)
        if x.shape[0] == 1:
            diff.fill(0.0)
        else:
            np.subtract(x[1:], x[:-1], out=diff[1:], dtype=np.float64)
            np.subtract(x[0], x[-1], out=diff[0], dtype=np.float64)
            diff /= step
        return np.moveaxis(diff, 0, axis)

    h_new = np.empty_like(h)
    for c in range(3):
        b, d = (c + 1) % 3, (c + 2) % 3
        curl = forward(e[d], b, steps[b]) - forward(e[b], d, steps[d])
        h_new[c] = h[c] - dt * curl / mu[c]
    out = np.empty((6, *e.shape[1:]), dtype=np.float64)
    for c in range(3):
        b, d = (c + 1) % 3, (c + 2) % 3
        curl = backward(h_new[d], b, steps[b]) - backward(h_new[b], d, steps[d])
        loss = sigma[c] * (dt * 0.5)
        out[c] = ((epsilon[c] - loss) * e[c] + dt * curl) / (epsilon[c] + loss)
        out[3 + c] = h_new[c]
    return out.astype(dtype)


def _scalar_reference(arrays, params):
    """Literal per-point loop in float64, used only on small grids."""
    dtype = np.dtype(arrays['e'].dtype)
    e = np.asarray(arrays['e'], dtype=np.float64)
    h = np.asarray(arrays['h'], dtype=np.float64)
    epsilon = np.asarray(arrays['epsilon'], dtype=np.float64)
    sigma = np.asarray(arrays['sigma'], dtype=np.float64)
    mu = np.asarray(arrays['mu'], dtype=np.float64)
    nx, ny, nz = e.shape[1:]
    steps = tuple(float(v) for v in params['spacing'])
    dt = float(params['dt'])

    def val(array, component, index):
        return float(array[component, index[0], index[1], index[2]])

    h_new = np.empty((3, nx, ny, nz), dtype=np.float64)
    for c in range(3):
        b, d = (c + 1) % 3, (c + 2) % 3
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    base = [i, j, k]
                    nb = list(base)
                    nb[b] = (nb[b] + 1) % e.shape[1 + b]
                    nd = list(base)
                    nd[d] = (nd[d] + 1) % e.shape[1 + d]
                    curl = ((val(e, d, nb) - val(e, d, base)) / steps[b]
                            - (val(e, b, nd) - val(e, b, base)) / steps[d])
                    h_new[c, i, j, k] = (val(h, c, base)
                                         - dt * curl / val(mu, c, base))

    out = np.empty((6, nx, ny, nz), dtype=np.float64)
    for c in range(3):
        b, d = (c + 1) % 3, (c + 2) % 3
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    base = [i, j, k]
                    pb = list(base)
                    pb[b] = (pb[b] - 1) % e.shape[1 + b]
                    pd = list(base)
                    pd[d] = (pd[d] - 1) % e.shape[1 + d]
                    curl = ((val(h_new, d, base) - val(h_new, d, pb)) / steps[b]
                            - (val(h_new, b, base) - val(h_new, b, pd)) / steps[d])
                    eps = val(epsilon, c, base)
                    loss = val(sigma, c, base) * (dt * 0.5)
                    out[c, i, j, k] = (((eps - loss) * val(e, c, base)
                                        + dt * curl) / (eps + loss))
                    out[3 + c, i, j, k] = h_new[c, i, j, k]
    return out.astype(dtype)


def physical_checks():
    """Analytic constant/loss cases, single-point degeneracy and sync pulse."""
    for dtype in (np.float32, np.float64):
        dtp = np.dtype(dtype)
        tag = dtp.name

        # Uniform constant fields on a non-cubic periodic grid: all curls are
        # zero, H is unchanged, and each E component follows the trapezoid
        # loss factor.  Ex uses task example eps=2, sigma=0.5, dt=0.2, E=1.
        shape = (2, 3, 4)
        dt = 0.2
        arrays = _constant_arrays(
            shape, dtp,
            [1.0, -2.0, 3.0], [0.3, -0.4, 0.5],
            [2.0, 3.0, 4.0], [0.5, 0.0, 0.25], [1.5, 2.0, 2.5],
        )
        e0 = np.array([1.0, -2.0, 3.0], dtype=np.float64)
        h0 = np.array([0.3, -0.4, 0.5], dtype=np.float64)
        eps0 = np.array([2.0, 3.0, 4.0], dtype=np.float64)
        sig0 = np.array([0.5, 0.0, 0.25], dtype=np.float64)
        loss0 = sig0 * (dt * 0.5)
        e1 = (eps0 - loss0) * e0 / (eps0 + loss0)
        expected = np.concatenate((
            np.broadcast_to(e1.reshape(3, 1, 1, 1), (3, *shape)),
            np.broadcast_to(h0.reshape(3, 1, 1, 1), (3, *shape)),
        ), axis=0).astype(dtp)
        yield (Case('fused-constant-' + tag, arrays,
                    {'spacing': SPACING, 'dt': dt}), expected)

        # Lossless constant fields must be returned unchanged in both planes.
        zeros = _constant_arrays(
            shape, dtp,
            [1.0, -2.0, 3.0], [0.3, -0.4, 0.5],
            [2.0, 3.0, 4.0], [0.0, 0.0, 0.0], [1.5, 2.0, 2.5],
        )
        yield (Case('fused-lossless-constant-' + tag, zeros,
                    {'spacing': SPACING, 'dt': dt}),
               np.concatenate((zeros['e'], zeros['h']), axis=0))

        # (1,1,1): every neighbour wraps onto the same point, so curls are zero
        # while the per-component trapezoid E update still acts.
        single = _constant_arrays(
            (1, 1, 1), dtp,
            [1.0, 2.0, 3.0], [0.5, -0.5, 0.25],
            [2.0, 3.0, 4.0], [0.5, 0.0, 0.25], [1.0, 2.0, 3.0],
        )
        e_s = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        h_s = np.array([0.5, -0.5, 0.25], dtype=np.float64)
        eps_s = np.array([2.0, 3.0, 4.0], dtype=np.float64)
        sig_s = np.array([0.5, 0.0, 0.25], dtype=np.float64)
        loss_s = sig_s * (dt * 0.5)
        e_s_new = (eps_s - loss_s) * e_s / (eps_s + loss_s)
        expected_s = np.concatenate((e_s_new, h_s)).reshape(6, 1, 1, 1).astype(dtp)
        yield (Case('fused-single-point-' + tag, single,
                    {'spacing': (1.0, 1.0, 1.0), 'dt': dt}), expected_s)

        # Single E_z pulse: the new H faces feed E(n+1); using the old zero H
        # would leave E_y and the other new E components untouched.
        shape = (2, 2, 2)
        e = np.zeros((3, *shape), dtype=dtp)
        e[2, 0, 0, 0] = 1.0
        pulse = {
            'e': e,
            'h': np.zeros((3, *shape), dtype=dtp),
            'epsilon': np.ones((3, *shape), dtype=dtp),
            'sigma': np.zeros((3, *shape), dtype=dtp),
            'mu': np.ones((3, *shape), dtype=dtp),
        }
        params = {'spacing': (1.0, 1.0, 1.0), 'dt': 1.0}
        yield (Case('fused-sync-pulse-' + tag, pulse, params),
               _scalar_reference(pulse, params))


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    tol = 3e-5 if actual.dtype == np.float32 else 2e-12
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _unaligned_like(v):
    raw = np.empty(v.nbytes + 1, dtype=np.uint8)
    arr = raw[1:].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr


class OperatorTest(unittest.TestCase):
    def run_backend(self, backend):
        from emkernels.registry.candidates import candidates
        from emkernels.test.validation import validate

        class Adapter:
            name = backend
            xp = np

            def prepare(self, arrays):
                return {k: self.xp.asarray(v) for k, v in arrays.items()}

            def to_host(self, x):
                return x if self.xp is np else x.get()

            def sync(self):
                if self.xp is not np:
                    self.xp.cuda.get_current_stream().synchronize()

        device = Adapter()
        if backend == 'cuda':
            import cupy as cp
            device.xp = cp
        for candidate in candidates(OP, device):
            validate(candidate, OP, device)

    def test_numpy_registered_candidates(self):
        self.run_backend('numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_registered_candidates(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            self.run_backend('cuda')

    def test_physical_checks(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for case, expected in physical_checks():
            with self.subTest(case=case.name):
                out = f(**case.arrays, **case.params)
                _assert_close(self, out, expected)

    def test_shapes_and_oracle(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shapes = [(1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1),
                  (2, 3, 4), (4, 3, 2), (17, 19, 23)]
        params = _params()
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(shapes):
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    arrays = _arrays(shape, dtype, 700 + index)
                    before = {k: v.tobytes() for k, v in arrays.items()}
                    out = f(**arrays, **params)
                    _assert_close(self, out, cpu_reference(arrays, params))
                    self.assertEqual(out.shape, (6, *shape))
                    self.assertTrue(out.flags.c_contiguous)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_scalar_loop_reference(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = {'spacing': SPACING, 'dt': 0.3}
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 2, 3), dtype, 760)
            with self.subTest(dtype=np.dtype(dtype).name):
                out = f(**arrays, **params)
                expected = _scalar_reference(arrays, params)
                _assert_close(self, out, expected)
                _assert_close(self, cpu_reference(arrays, params), expected)

    def test_packing_and_two_op_consistency(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        mag = get_operator('fdtd.yee_magnetic_field_update_3d', 'numpy')
        elec = get_operator('fdtd.yee_electric_field_update_3d', 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3),
                                           (2, 3, 4))):
                arrays = _arrays(shape, dtype, 2700 + index)
                out = f(**arrays, **params)
                h_new = mag(e=arrays['e'], h=arrays['h'], mu=arrays['mu'],
                            spacing=params['spacing'], dt=params['dt'])
                e_new = elec(e=arrays['e'], h=h_new, epsilon=arrays['epsilon'],
                             sigma=arrays['sigma'], spacing=params['spacing'],
                             dt=params['dt'])
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    np.testing.assert_allclose(
                        out[:3].astype(np.float64), e_new.astype(np.float64),
                        rtol=tol, atol=tol)
                    np.testing.assert_allclose(
                        out[3:].astype(np.float64), h_new.astype(np.float64),
                        rtol=tol, atol=tol)
                    _assert_close(self, out,
                                  cpu_reference(arrays, params))

    def test_two_step_composition(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 2, 3), dtype, 2780)
            out1 = f(**arrays, **params)
            second = dict(arrays)
            second['e'] = out1[:3].copy()
            second['h'] = out1[3:].copy()
            out2 = f(**second, **params)
            with self.subTest(dtype=np.dtype(dtype).name):
                _assert_close(self, out2, cpu_reference(second, params))

    def test_sync_counterexample(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        mag = get_operator('fdtd.yee_magnetic_field_update_3d', 'numpy')
        elec = get_operator('fdtd.yee_electric_field_update_3d', 'numpy')
        shape = (2, 2, 2)
        spacing = (1.0, 1.0, 1.0)
        dt = 1.0
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            e = np.zeros((3, *shape), dtype=dtype)
            e[2, 0, 0, 0] = 1.0
            h = np.zeros((3, *shape), dtype=dtype)
            epsilon = np.ones((3, *shape), dtype=dtype)
            sigma = np.zeros((3, *shape), dtype=dtype)
            mu = np.ones((3, *shape), dtype=dtype)
            out = f(e=e, h=h, epsilon=epsilon, sigma=sigma, mu=mu,
                    spacing=spacing, dt=dt)
            h_new = mag(e=e, h=h, mu=mu, spacing=spacing, dt=dt)
            e_new = elec(e=e, h=h_new, epsilon=epsilon, sigma=sigma,
                         spacing=spacing, dt=dt)
            wrong_old_h = elec(e=e, h=h, epsilon=epsilon, sigma=sigma,
                               spacing=spacing, dt=dt)
            with self.subTest(dtype=np.dtype(dtype).name):
                np.testing.assert_allclose(out[:3], e_new,
                                           rtol=tol, atol=tol)
                np.testing.assert_allclose(out[3:], h_new,
                                           rtol=tol, atol=tol)
                self.assertGreater(
                    float(np.max(np.abs(out[:3].astype(np.float64)
                                       - wrong_old_h.astype(np.float64)))),
                    0.25)
                self.assertFalse(np.allclose(out[:3], wrong_old_h,
                                             rtol=tol, atol=tol))

    def test_identities(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            arrays = _arrays((2, 3, 4), dtype, 2300)
            zero = dict(arrays, e=np.zeros_like(arrays["e"]), h=np.zeros_like(arrays["h"]))
            with self.subTest(dtype=np.dtype(dtype).name, check='zero'):
                _assert_close(self, f(**zero, **params),
                              np.zeros((6, 2, 3, 4), dtype=dtype))
            alpha = 0.75
            scaled = dict(arrays)
            scaled['e'] = (alpha * arrays['e']).astype(dtype)
            scaled['h'] = (alpha * arrays['h']).astype(dtype)
            base = f(**arrays, **params).astype(np.float64)
            got = f(**scaled, **params).astype(np.float64)
            with self.subTest(dtype=np.dtype(dtype).name, check='scaling'):
                np.testing.assert_allclose(got, alpha * base,
                                           rtol=tol, atol=tol)

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        arrays = _arrays((2, 3, 4), np.float32, 2350)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**arrays, spacing=SPACING, dt=DT)
        _assert_close(self, out, cpu_reference(arrays, _params()))

    def test_direct_numpy_entry(self):
        from emkernels.ops.fdtd.yee_fused_step_3d import (
            yee_fused_step_3d as call)
        arrays = _arrays((2, 3, 4), np.float64, 2360)
        out = call(**arrays, spacing=SPACING, dt=DT)
        _assert_close(self, out, cpu_reference(arrays, _params()))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 3, 4), dtype, 2400)
            if dtype == np.float32:
                for spacing in (SPACING, list(SPACING)):
                    out = f(**arrays, spacing=spacing, dt=DT)
                    _assert_close(self, out, cpu_reference(
                        arrays, {'spacing': spacing, 'dt': DT}))
            for dt in (DT, 1, np.float64(DT)):
                out = f(**arrays, spacing=SPACING, dt=dt)
                _assert_close(self, out,
                              cpu_reference(arrays,
                                            {'spacing': SPACING,
                                             'dt': float(dt)}))

            common_bad = (0, -0.1, np.nan, np.inf, -np.inf, True, False,
                          np.bool_(True), '0.04', 1 + 2j, None)
            bad_dt = list(common_bad)
            if dtype == np.float32:
                bad_dt.extend((1e-99, 1e300, -1e300))
            for bad in bad_dt:
                with self.subTest(dtype=np.dtype(dtype).name, dt=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, spacing=SPACING, dt=bad)

            bad_spacings = [(1, 2), (1, 2, 3, 4), (0.0, 1.0, 1.0),
                            (-1.0, 1.0, 1.0), (np.nan, 1.0, 1.0),
                            (np.inf, 1.0, 1.0), (True, 1.0, 1.0),
                            1.0, None, 'bad']
            for spacing in bad_spacings:
                with self.subTest(dtype=np.dtype(dtype).name,
                                  spacing=spacing):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, spacing=spacing, dt=DT)

            other = np.float64 if dtype == np.float32 else np.float32
            for key in ('e', 'h', 'epsilon', 'sigma', 'mu'):
                value = arrays[key]
                bad_arrays = [
                    value.astype(np.int32),
                    value.astype(other),
                    value.astype(np.float16),
                    value.astype(np.complex64),
                    value[..., ::-1],
                    value[..., :0],
                    value[:1],
                    value[:2],
                    value[None, ...],
                    value.reshape(3, -1),
                    value[..., :-1],
                    _unaligned_like(value),
                    np.array(1.0, dtype=dtype),
                ]
                for bad in bad_arrays:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=np.dtype(dtype).name, key=key,
                                      shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified, spacing=SPACING, dt=DT)

        arrays = _arrays((2, 3, 4), np.float32, 2401)
        for bad in (1.0, [1.0, 2.0], None):
            for dt in (DT, 'bad'):
                with self.subTest(bad=bad, dt=dt):
                    with self.assertRaises((TypeError, ValueError)):
                        f(e=bad, h=arrays['h'], epsilon=arrays['epsilon'],
                          sigma=arrays['sigma'], mu=arrays['mu'],
                          spacing=SPACING, dt=dt, backend='numpy')
        with self.assertRaises(ValueError):
            f(**arrays, spacing=SPACING, dt=DT, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, spacing=SPACING, dt=DT,
              implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_entry_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        params = _params()
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3),
                                           (5, 3, 4), (17, 19, 23))):
                host = _arrays(shape, dtype, 3000 + index)
                before = {k: v.copy() for k, v in host.items()}
                expected = cpu_reference(host, params)
                stream = cp.cuda.Stream(non_blocking=True)
                explicit = None
                with stream:
                    device = {k: cp.asarray(v) for k, v in host.items()}
                    out = f(**device, **params)
                    if index == 0:
                        explicit = f_explicit(**device, **params)
                stream.synchronize()
                actual = cp.asnumpy(out)
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    _assert_close(self, actual, expected)
                    for key, value in device.items():
                        np.testing.assert_array_equal(cp.asnumpy(value),
                                                      before[key])
                        self.assertFalse(cp.may_share_memory(out, value))
                    if explicit is not None:
                        _assert_close(self, cp.asnumpy(explicit), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_direct_entry(self):
        import cupy as cp
        from emkernels.ops.fdtd.yee_fused_step_3d import (
            yee_fused_step_3d as call)
        host = _arrays((2, 3, 4), np.float64, 3200)
        device = {k: cp.asarray(v) for k, v in host.items()}
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            out = call(**device, spacing=SPACING, dt=DT)
        stream.synchronize()
        _assert_close(self, cp.asnumpy(out), cpu_reference(host, _params()))


class RealShapes(unittest.TestCase):
    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_large_double(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.workloads import make_case
        f = get_operator(OP, 'cuda')
        for i, m in enumerate((32, 64, 128)):
            case = make_case(OP, (m,) * 3, 'float64', 20261230 + i)
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            np.testing.assert_allclose(
                got, cpu_reference(case.arrays, case.params),
                rtol=2e-12, atol=2e-12)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_large_single(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.workloads import make_case
        f = get_operator(OP, 'cuda')
        for i, m in enumerate((32, 64, 128)):
            case = make_case(OP, (m,) * 3, 'float32', 20262230 + i)
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            np.testing.assert_allclose(
                got, cpu_reference(case.arrays, case.params),
                rtol=3e-5, atol=3e-5)
