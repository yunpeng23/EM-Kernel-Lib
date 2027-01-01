"""Independent double-precision oracle and checks for material coefficients."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.yee_material_coefficient_3d'
SHAPE = (3, 4, 5)
DT = 0.04


def _arrays(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    return {
        'epsilon': rng.uniform(1.0, 4.0, (3, *shape)).astype(dtype),
        'sigma': rng.uniform(0.0, 0.5, (3, *shape)).astype(dtype),
    }


def _params():
    return {'dt': DT}


def cpu_reference(arrays, params):
    """Independent float64 component-wise reference, cast to input dtype."""
    dtype = arrays['epsilon'].dtype
    epsilon = np.asarray(arrays['epsilon'], dtype=np.float64)
    sigma = np.asarray(arrays['sigma'], dtype=np.float64)
    dt = float(params['dt'])
    out = np.empty((6, *epsilon.shape[1:]), dtype=np.float64)
    for c in range(3):
        loss = sigma[c] * (dt * 0.5)
        den = epsilon[c] + loss
        out[c] = (epsilon[c] - loss) / den
        out[3 + c] = dt / den
    return out.astype(dtype)


def _constant_case(name, dtype, shape, eps_values, sigma_values, dt):
    eps = np.asarray(eps_values, dtype=np.float64).reshape(3, 1, 1, 1)
    sig = np.asarray(sigma_values, dtype=np.float64).reshape(3, 1, 1, 1)
    arrays = {
        'epsilon': np.broadcast_to(eps, (3, *shape)).astype(dtype).copy(),
        'sigma': np.broadcast_to(sig, (3, *shape)).astype(dtype).copy(),
    }
    loss = sig * (dt * 0.5)
    den = eps + loss
    expected = np.concatenate(((eps - loss) / den, dt / den), axis=0)
    expected = np.broadcast_to(expected, (6, *shape)).astype(dtype).copy()
    return Case(name, arrays, {'dt': dt}), expected


def physical_checks():
    """Analytic/limit cases: hand example, lossless, critical loss, constants."""
    for dtype in (np.float32, np.float64):
        tag = np.dtype(dtype).name

        # Contract hand example, shape (1,1,1), dt=0.5.
        eps = np.array([2.0, 3.0, 4.0], dtype=dtype).reshape(3, 1, 1, 1)
        sig = np.array([0.0, 1.0, 2.0], dtype=dtype).reshape(3, 1, 1, 1)
        arrays = {'epsilon': eps.copy(), 'sigma': sig.copy()}
        expected = np.array(
            [1.0, 11.0 / 13.0, 7.0 / 9.0, 0.25, 2.0 / 13.0, 1.0 / 9.0],
            dtype=np.float64,
        ).reshape(6, 1, 1, 1).astype(dtype)
        yield Case(f'material-coeff-hand-{tag}', arrays, {'dt': 0.5}), expected

        # Zero conductivity: Ca must be exactly 1, Cb = dt / epsilon.
        shape = (2, 3, 4)
        rng = np.random.default_rng(910)
        eps = rng.uniform(1.0, 5.0, (3, *shape)).astype(dtype)
        sig = np.zeros((3, *shape), dtype=dtype)
        dt = 0.2
        expected = np.empty((6, *shape), dtype=np.float64)
        expected[:3] = 1.0
        expected[3:] = float(dt) / eps.astype(np.float64)
        yield (Case(f'material-coeff-lossless-{tag}',
                    {'epsilon': eps, 'sigma': sig}, {'dt': dt}),
               expected.astype(dtype))

        # Critical loss sigma*dt/2 = epsilon: Ca must be exactly zero.
        yield _constant_case(f'material-coeff-critical-{tag}', dtype,
                             (2, 2, 3), [2.0, 3.0, 4.0],
                             [8.0, 12.0, 16.0], 0.5)

        # Spatially constant materials produce spatially constant coefficients.
        yield _constant_case(f'material-coeff-constant-{tag}', dtype,
                             (2, 3, 4), [1.5, 2.5, 3.5],
                             [0.1, 0.2, 0.3], 0.08)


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

    def test_numpy(self):
        self.run_backend('numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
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
                    self.assertTrue(out.flags.c_contiguous)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_identities(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            for index, shape in enumerate(((2, 3, 4), (4, 5, 6))):
                arrays = _arrays(shape, dtype, 2300 + index)
                out = f(**arrays, **params)
                ca = out[:3].astype(np.float64)
                cb = out[3:].astype(np.float64)
                sigma = arrays['sigma'].astype(np.float64)
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    self.assertTrue(np.all(cb > 0))
                    self.assertTrue(np.all(np.abs(ca) <= 1.0 + tol))
                    np.testing.assert_allclose(ca + sigma * cb, 1.0,
                                               rtol=tol, atol=tol)

            # Constant material values must stay spatially constant.
            shape = (2, 3, 4)
            arrays = {
                'epsilon': np.broadcast_to(
                    np.array([1.5, 2.5, 3.5], dtype=dtype).reshape(3, 1, 1, 1),
                    (3, *shape)).copy(),
                'sigma': np.broadcast_to(
                    np.array([0.1, 0.2, 0.3], dtype=dtype).reshape(3, 1, 1, 1),
                    (3, *shape)).copy(),
            }
            out = f(**arrays, **params)
            for plane in range(6):
                self.assertTrue(np.all(out[plane] == out[plane, 0, 0, 0]))

    def test_component_isolation(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        shape = (3, 4, 5)
        for dtype in (np.float32, np.float64):
            base = _arrays(shape, dtype, 2250)
            baseline = f(**base, **params)
            profile = (np.arange(np.prod(shape), dtype=np.float64)
                       .reshape(shape) + 1.0) / (np.prod(shape) + 1.0)
            for component in range(3):
                modified = {k: v.copy() for k, v in base.items()}
                modified['epsilon'][component] = (
                    modified['epsilon'][component] *
                    (1.0 + 0.25 * profile)).astype(dtype)
                modified['sigma'][component] = (
                    modified['sigma'][component] +
                    0.1 * profile).astype(dtype)
                out = f(**modified, **params)
                with self.subTest(dtype=np.dtype(dtype).name,
                                  component=component):
                    _assert_close(self, out, cpu_reference(modified, params))
                    for other in range(3):
                        if other != component:
                            self.assertTrue(np.array_equal(
                                out[other], baseline[other]))
                            self.assertTrue(np.array_equal(
                                out[3 + other], baseline[3 + other]))

    def test_yee_cross_check(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        yee = get_operator('fdtd.yee_electric_field_update_3d', 'numpy')
        spacing = (0.7, 1.1, 0.9)
        dt = 0.04
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            for index, shape in enumerate(((1, 2, 3), (2, 3, 4), (4, 5, 3))):
                rng = np.random.default_rng(2600 + index)
                e = rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype)
                h = rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype)
                epsilon = rng.uniform(1.0, 4.0, (3, *shape)).astype(dtype)
                sigma = rng.uniform(0.0, 0.5, (3, *shape)).astype(dtype)
                coeff = f(epsilon=epsilon, sigma=sigma, dt=dt)
                expected_yee = yee(e, h, epsilon, sigma, spacing, dt)

                e64 = e.astype(np.float64)
                h64 = h.astype(np.float64)
                dx, dy, dz = spacing
                curl = np.empty_like(h64)
                curl[0] = ((h64[2] - np.roll(h64[2], 1, axis=1)) / dy -
                           (h64[1] - np.roll(h64[1], 1, axis=2)) / dz)
                curl[1] = ((h64[0] - np.roll(h64[0], 1, axis=2)) / dz -
                           (h64[2] - np.roll(h64[2], 1, axis=0)) / dx)
                curl[2] = ((h64[1] - np.roll(h64[1], 1, axis=0)) / dx -
                           (h64[0] - np.roll(h64[0], 1, axis=1)) / dy)
                combined = (coeff[:3].astype(np.float64) * e64 +
                            coeff[3:].astype(np.float64) * curl)
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    np.testing.assert_allclose(
                        combined, expected_yee.astype(np.float64),
                        rtol=tol, atol=tol)

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        arrays = _arrays((2, 3, 4), np.float32, 2350)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**arrays, dt=DT)
        _assert_close(self, out, cpu_reference(arrays, {'dt': DT}))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 3, 4), dtype, 2400)
            for dt in (DT, 1, np.float64(DT)):
                out = f(**arrays, dt=dt)
                _assert_close(self, out,
                              cpu_reference(arrays, {'dt': float(dt)}))

            common_bad = (0, -0.1, np.nan, np.inf, -np.inf, True, False,
                          np.bool_(True), '0.04', 1 + 2j, None)
            bad_dt = list(common_bad)
            if dtype == np.float32:
                bad_dt.extend((1e-99, 1e300, -1e300))
            for bad in bad_dt:
                with self.subTest(dtype=np.dtype(dtype).name, dt=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, dt=bad)

            other = np.float64 if dtype == np.float32 else np.float32
            for key in ('epsilon', 'sigma'):
                value = arrays[key]
                bad_arrays = [
                    value.astype(np.int32),
                    value.astype(other),
                    value.astype(np.float16),
                    value[..., ::-1],
                    value[..., :0],
                    value[:1],
                    value[:2],
                    value[None, ...],
                    value.reshape(3, -1),
                    _unaligned_like(value),
                ]
                for bad in bad_arrays:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=np.dtype(dtype).name, key=key,
                                      shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified, dt=DT)

        arrays = _arrays((2, 3, 4), np.float32, 2401)
        for bad in (1.0, [1.0, 2.0], None):
            with self.assertRaises((TypeError, ValueError)):
                f(epsilon=bad, sigma=arrays['sigma'], dt=DT,
                  backend='numpy')
        with self.assertRaises(ValueError):
            f(**arrays, dt=DT, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, dt=DT, implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        params = _params()
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3), (5, 3, 4),
                                           (17, 19, 23))):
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


class PublicEntry(unittest.TestCase):
    def test_public_binding(self):
        from emkernels import fdtd
        from emkernels.registry import registration
        self.assertIs(getattr(fdtd, OP.split('.')[1]), registration(OP).call)
