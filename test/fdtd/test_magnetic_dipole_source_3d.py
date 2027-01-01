"""Independent double-precision oracle, analytic checks and true-entry tests
for fdtd.magnetic_dipole_source_3d."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.magnetic_dipole_source_3d'
SHAPE = (3, 4, 5)
DT = 0.04


def _arrays(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    return {
        'h': rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype),
        'm': rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype),
        'mu': rng.uniform(1.0, 4.0, (3, *shape)).astype(dtype),
    }


def _params():
    return {'dt': DT}


def cpu_reference(arrays, params):
    """Independent float64 component-wise oracle, cast back to input dtype.

    Computes (mu*h - dt*m) / mu pointwise with float64 NumPy arithmetic and
    never calls operator, kernel or reference helpers.
    """
    dtype = arrays['h'].dtype
    h = np.asarray(arrays['h'], dtype=np.float64)
    m = np.asarray(arrays['m'], dtype=np.float64)
    mu = np.asarray(arrays['mu'], dtype=np.float64)
    dt = float(params['dt'])
    out = np.empty(h.shape, dtype=np.float64)
    for c in range(3):
        out[c] = (mu[c] * h[c] - dt * m[c]) / mu[c]
    return out.astype(dtype)


def _scalar_reference(arrays, dt):
    """Literal per-point Python loop in float64 for small grids."""
    h = arrays['h']
    m = arrays['m']
    mu = arrays['mu']
    dtype = h.dtype
    out = np.empty(h.shape, dtype=np.float64)
    for c in range(h.shape[0]):
        for i in range(h.shape[1]):
            for k in range(h.shape[2]):
                for n in range(h.shape[3]):
                    hv = float(h[c, i, k, n])
                    mv = float(m[c, i, k, n])
                    uv = float(mu[c, i, k, n])
                    out[c, i, k, n] = (uv * hv - float(dt) * mv) / uv
    return out.astype(dtype)


def physical_checks():
    """Analytic hand example, algebraic limits and source-isolation cases."""
    for dtype in (np.float32, np.float64):
        dtype = np.dtype(dtype)
        tag = dtype.name

        # Contract 2.2 hand example: (1,1,1), mu=1.5, Mx=4, dt=0.5.
        shape = (1, 1, 1)
        h = np.zeros((3, *shape), dtype=dtype)
        m = np.zeros((3, *shape), dtype=dtype)
        m[0, 0, 0, 0] = 4.0
        mu = np.full((3, *shape), 1.5, dtype=dtype)
        expected = np.zeros((3, *shape), dtype=dtype)
        expected[0, 0, 0, 0] = -4.0 / 3.0
        yield (Case('magnetic-dipole-hand-' + tag,
                    {'h': h, 'm': m, 'mu': mu}, {'dt': 0.5}),
               expected)

        # Zero magnetic current leaves the old field unchanged.
        for shape in ((1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1), (2, 3, 4)):
            arrays = _arrays(shape, dtype,
                             810 + shape[0] * 100 + shape[1] * 10 + shape[2])
            arrays['m'].fill(0.0)
            yield (Case('magnetic-dipole-zero-source-' + tag + '-' + str(shape),
                        arrays, {'dt': DT}),
                   arrays['h'].copy())

        # One presampled x-directed point magnetic current only changes one Hx.
        shape = (2, 3, 4)
        h = np.zeros((3, *shape), dtype=dtype)
        m = np.zeros((3, *shape), dtype=dtype)
        m[0, 1, 2, 3] = 6.0
        mu = np.full((3, *shape), 2.0, dtype=dtype)
        expected = np.zeros((3, *shape), dtype=dtype)
        expected[0, 1, 2, 3] = -1.2
        yield (Case('magnetic-dipole-point-sample-' + tag,
                    {'h': h, 'm': m, 'mu': mu}, {'dt': 0.4}),
               expected)

        # Doubling mu halves the source increment for every component.
        shape = (2, 3, 4)
        m = _arrays(shape, dtype, 820)['m']
        for factor, mu_value in ((1, 2.0), (2, 4.0)):
            h = np.zeros((3, *shape), dtype=dtype)
            mu = np.full((3, *shape), mu_value, dtype=dtype)
            expected = (-0.5 * m.astype(np.float64) / mu_value).astype(dtype)
            yield (Case('magnetic-dipole-mu-' + str(factor) + 'x-' + tag,
                        {'h': h, 'm': m.copy(), 'mu': mu}, {'dt': 0.5}),
                   expected)

        # Different per-component constants remain independent across planes.
        shape = (2, 3, 4)
        h_const = np.array([1.0, -2.0, 3.0], dtype=dtype).reshape(3, 1, 1, 1)
        m_const = np.array([3.0, -4.0, 5.0], dtype=dtype).reshape(3, 1, 1, 1)
        mu_const = np.array([2.0, 4.0, 5.0], dtype=dtype).reshape(3, 1, 1, 1)
        arrays = {
            'h': np.broadcast_to(h_const, (3, *shape)).copy(),
            'm': np.broadcast_to(m_const, (3, *shape)).copy(),
            'mu': np.broadcast_to(mu_const, (3, *shape)).copy(),
        }
        expected_const = (
            (mu_const.astype(np.float64) * h_const.astype(np.float64) -
             0.25 * m_const.astype(np.float64)) /
            mu_const.astype(np.float64))
        expected = np.broadcast_to(
            expected_const, (3, *shape)).astype(dtype).copy()
        yield (Case('magnetic-dipole-component-constants-' + tag,
                    arrays, {'dt': 0.25}), expected)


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
                    self.assertTrue(out.flags.c_contiguous)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_scalar_loop_reference(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = {'dt': 0.3}
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 3, 4), dtype, 760)
            with self.subTest(dtype=np.dtype(dtype).name):
                out = f(**arrays, **params)
                expected = _scalar_reference(arrays, params['dt'])
                _assert_close(self, out, expected)
                _assert_close(self, cpu_reference(arrays, params), expected)

    def test_identities(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            shape = (2, 3, 4)
            a = _arrays(shape, dtype, 2300)
            b = _arrays(shape, dtype, 2301)
            h64 = a['h'].astype(np.float64)

            out_a = f(h=a['h'], m=a['m'], mu=a['mu'], dt=DT)
            delta_a = out_a.astype(np.float64) - h64
            with self.subTest(dtype=np.dtype(dtype).name, check='zero'):
                np.testing.assert_allclose(
                    f(h=a['h'], m=np.zeros_like(a['m']),
                      mu=a['mu'], dt=DT).astype(np.float64),
                    h64, rtol=tol, atol=tol)

            # Superposition of the two magnetic-source increments.
            out_b = f(h=a['h'], m=b['m'], mu=a['mu'], dt=DT)
            delta_b = out_b.astype(np.float64) - h64
            sum_m = (a['m'].astype(np.float64) +
                     b['m'].astype(np.float64)).astype(dtype)
            out_sum = f(h=a['h'], m=sum_m, mu=a['mu'], dt=DT)
            with self.subTest(dtype=np.dtype(dtype).name,
                              check='superposition'):
                np.testing.assert_allclose(
                    out_sum.astype(np.float64) - h64,
                    delta_a + delta_b, rtol=tol, atol=tol)

            # Homogeneity in M.
            alpha = 0.75
            out_alpha = f(h=a['h'], m=(alpha * a['m']).astype(dtype),
                          mu=a['mu'], dt=DT)
            with self.subTest(dtype=np.dtype(dtype).name, check='scaling'):
                np.testing.assert_allclose(
                    out_alpha.astype(np.float64) - h64, alpha * delta_a,
                    rtol=tol, atol=tol)

            # Doubling mu halves the increment (h kept fixed).
            out_mu = f(h=a['h'], m=a['m'],
                       mu=(2.0 * a['mu']).astype(dtype), dt=DT)
            with self.subTest(dtype=np.dtype(dtype).name,
                              check='mu-scaling'):
                np.testing.assert_allclose(
                    out_mu.astype(np.float64) - h64, 0.5 * delta_a,
                    rtol=tol, atol=tol)

    def test_component_isolation(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (3, 4, 5)
        for dtype in (np.float32, np.float64):
            base = _arrays(shape, dtype, 2250)
            baseline = f(**base, dt=DT)
            profile = (np.arange(np.prod(shape), dtype=np.float64)
                       .reshape(shape) + 1.0) / (np.prod(shape) + 1.0)
            for component in range(3):
                modified = {k: v.copy() for k, v in base.items()}
                modified['m'][component] = (
                    modified['m'][component] + profile).astype(dtype)
                out = f(**modified, dt=DT)
                with self.subTest(dtype=np.dtype(dtype).name,
                                  component=component):
                    _assert_close(self, out, cpu_reference(modified, _params()))
                    for other in range(3):
                        if other != component:
                            self.assertTrue(np.array_equal(
                                out[other], baseline[other]))

    def test_cross_check_with_magnetic_update(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        yee = get_operator('fdtd.yee_magnetic_field_update_3d', 'numpy')
        spacing = (0.7, 1.1, 0.9)
        dt = 0.04
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3),
                                           (2, 3, 4), (4, 5, 3))):
                arrays = _arrays(shape, dtype, 2600 + index)
                # Spatially constant E has zero periodic forward curl, so the
                # source-free update must preserve H.
                e_const = np.array([1.2, -0.5, 0.8], dtype=dtype).reshape(
                    3, 1, 1, 1)
                e = np.broadcast_to(e_const, (3, *shape)).copy()
                theirs = yee(e=e, h=arrays['h'], mu=arrays['mu'],
                             spacing=spacing, dt=dt)
                ours = f(h=arrays['h'], m=np.zeros_like(arrays['m']),
                         mu=arrays['mu'], dt=dt)
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    np.testing.assert_allclose(
                        theirs.astype(np.float64),
                        arrays['h'].astype(np.float64), rtol=tol, atol=tol)
                    np.testing.assert_allclose(
                        ours.astype(np.float64),
                        theirs.astype(np.float64), rtol=tol, atol=tol)

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        arrays = _arrays((2, 3, 4), np.float32, 2350)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**arrays, dt=DT)
        _assert_close(self, out, cpu_reference(arrays, {'dt': DT}))

    def test_direct_numpy_entry(self):
        from emkernels.ops.fdtd.magnetic_dipole_source_3d import (
            magnetic_dipole_source_3d as call)
        arrays = _arrays((2, 3, 4), np.float64, 2360)
        out = call(**arrays, dt=DT)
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
            for key in ('h', 'm', 'mu'):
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
                            f(**modified, dt=DT)

        arrays = _arrays((2, 3, 4), np.float32, 2401)
        for bad in (1.0, [1.0, 2.0], None):
            for dt in (DT, 'bad'):
                with self.subTest(bad=bad, dt=dt):
                    with self.assertRaises((TypeError, ValueError)):
                        f(h=bad, m=arrays['m'], mu=arrays['mu'],
                          dt=dt, backend='numpy')
        with self.assertRaises(ValueError):
            f(**arrays, dt=DT, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, dt=DT, implementation='not-an-implementation')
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

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_direct_entry(self):
        import cupy as cp
        from emkernels.ops.fdtd.magnetic_dipole_source_3d import (
            magnetic_dipole_source_3d as call)
        host = _arrays((2, 3, 4), np.float64, 3200)
        device = {k: cp.asarray(v) for k, v in host.items()}
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            out = call(**device, dt=DT)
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


class PublicEntry(unittest.TestCase):
    def test_public_binding(self):
        from emkernels import fdtd
        from emkernels.registry import registration
        self.assertIs(getattr(fdtd, OP.split('.')[1]), registration(OP).call)
