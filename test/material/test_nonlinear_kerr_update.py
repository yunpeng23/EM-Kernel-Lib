"""Independent double-precision reference and physical limit checks."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels.test.material.case_nonlinear_kerr_update import CASES, DTYPES, PARAMS, SMALL, make

OP = 'material.nonlinear_kerr_update'
SEEDS = (20270160, 20270161, 20270162)
EPS0 = 8.8541878128e-12


def cpu_reference(arrays, params):
    """Independent vectorized float64 reference, cast to input dtype."""
    e = np.asarray(arrays['e'], dtype=np.float64)
    chi3 = np.asarray(arrays['chi3'], dtype=np.float64)
    eps0 = float(params['eps0'])
    intensity = e[0] * e[0] + e[1] * e[1] + e[2] * e[2]
    factor = eps0 * chi3 * intensity
    out = np.stack((factor * e[0], factor * e[1], factor * e[2]), axis=0)
    return np.ascontiguousarray(out, dtype=arrays['e'].dtype)


def physical_checks():
    """Yield analytic/limit Case, expected pairs with matching shape and dtype."""
    eps0 = EPS0
    e = np.array([1.0e4, 0.0, 0.0], dtype=np.float64).reshape(3, 1, 1, 1)
    chi3 = np.array([1.0e-21], dtype=np.float64).reshape(1, 1, 1)
    expected = np.array([eps0 * 1.0e-9, 0.0, 0.0],
                        dtype=np.float64).reshape(3, 1, 1, 1)
    yield (Case('nonlinear-kerr-hand', {'e': e, 'chi3': chi3},
                {'eps0': eps0}), expected)

    shape = (2, 2, 3)
    e = np.zeros((3, *shape), dtype=np.float64)
    rng = np.random.default_rng(121)
    chi3 = rng.uniform(-1.0e-21, 1.0e-21, shape)
    yield (Case('nonlinear-kerr-zero-field', {'e': e, 'chi3': chi3},
                {'eps0': eps0}), np.zeros((3, *shape), dtype=np.float64))

    shape = (2, 3, 2)
    e = rng.uniform(-1.0e4, 1.0e4, (3, *shape))
    chi3 = np.zeros(shape, dtype=np.float64)
    yield (Case('nonlinear-kerr-zero-chi3', {'e': e, 'chi3': chi3},
                {'eps0': eps0}), np.zeros((3, *shape), dtype=np.float64))

    e = np.array([3.0e4, 4.0e4, 0.0], dtype=np.float64).reshape(3, 1, 1, 1)
    for label, sign in (('positive', 1.0), ('negative', -1.0)):
        chi3 = np.array([sign * 1.0e-21],
                        dtype=np.float64).reshape(1, 1, 1)
        factor = eps0 * sign * 1.0e-21 * 2.5e9
        expected = (factor * e.reshape(3)).reshape(3, 1, 1, 1)
        yield (Case('nonlinear-kerr-sign-' + label,
                    {'e': e.copy(), 'chi3': chi3}, {'eps0': eps0}), expected)


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    scale = float(np.max(np.abs(e))) if e.size else 0.0
    err = float(np.max(np.abs(a - e))) if e.size else 0.0
    if actual.dtype == np.float32:
        rtol, floor = 3e-5, 1e-36
    else:
        rtol, floor = 2e-12, 1e-30
    test.assertLessEqual(
        err, rtol * scale + floor,
        'max_abs_error=%r exceeds rtol=%r*scale=%r + floor=%r' % (
            err, rtol, scale, floor))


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
        shapes = list(dict.fromkeys(
            list(SMALL) + [(1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1),
                           (2, 3, 4), (4, 3, 2), (17, 19, 23)]))
        for dtype in DTYPES:
            for index, shape in enumerate(shapes):
                with self.subTest(shape=shape, dtype=dtype):
                    case = make(shape, dtype, 700 + index, PARAMS)
                    arrays, params = case.arrays, case.params
                    before = {k: v.tobytes() for k, v in arrays.items()}
                    out = f(**arrays, **params)
                    _assert_close(self, out, cpu_reference(arrays, params))
                    self.assertTrue(out.flags.c_contiguous)
                    self.assertEqual(out.dtype, arrays['e'].dtype)
                    self.assertEqual(out.shape, arrays['e'].shape)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        case = make((2, 3, 4), 'float32', 2350, PARAMS)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**case.arrays, **case.params)
        _assert_close(self, out, cpu_reference(case.arrays, case.params))

    def test_identities(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            case = make((2, 3, 2), dtype, 2320, PARAMS)
            arrays, params = case.arrays, case.params
            base = f(**arrays, **params)
            for alpha in (1.5, -1.5, -1.0):
                scaled_e = (arrays['e'].astype(np.float64) * alpha).astype(dt)
                out = f(e=scaled_e, chi3=arrays['chi3'], **params)
                expected = (base.astype(np.float64) * (alpha ** 3)).astype(dt)
                _assert_close(self, out, expected)

            shape = (2, 2, 2)
            rng = np.random.default_rng(2321)
            e_dt = rng.uniform(-1.0e4, 1.0e4, (3, *shape)).astype(dt)
            for sign in (1.0, -1.0):
                chi3_dt = np.full(shape, sign * 2.0e-21, dtype=dt)
                out = f(e=e_dt, chi3=chi3_dt, eps0=EPS0)
                e64 = e_dt.astype(np.float64)
                chi64 = chi3_dt.astype(np.float64)
                intensity = np.sum(e64 * e64, axis=0)
                out64 = out.astype(np.float64)
                dot = np.sum(out64 * e64, axis=0)
                expected_dot = EPS0 * chi64 * intensity * intensity
                _assert_close(self, dot.astype(dt), expected_dot.astype(dt))
                if sign > 0:
                    self.assertTrue(np.all(dot >= 0.0))
                else:
                    self.assertTrue(np.all(dot <= 0.0))
                cross = np.cross(e64, out64, axis=0)
                rtol = 3e-5 if dt == np.float32 else 2e-12
                floor = 1e-36 if dt == np.float32 else 1e-30
                limit = (rtol * 4.0 *
                         float(np.max(np.abs(e64)) * np.max(np.abs(out64))) +
                         floor)
                self.assertLessEqual(float(np.max(np.abs(cross))), limit)

        shape = (1, 1, 1)
        chi3 = np.full(shape, 1.0e-21, dtype=np.float64)
        e1 = np.array([1.0e4, 0.0, 0.0],
                      dtype=np.float64).reshape(3, 1, 1, 1)
        e2 = np.array([0.0, 1.0e4, 0.0],
                      dtype=np.float64).reshape(3, 1, 1, 1)
        p1 = f(e=e1, chi3=chi3, eps0=EPS0)
        p2 = f(e=e2, chi3=chi3, eps0=EPS0)
        p12 = f(e=e1 + e2, chi3=chi3, eps0=EPS0)
        self.assertFalse(np.allclose(p12, p1 + p2, rtol=1.0e-9, atol=0.0))
        self.assertGreater(
            float(np.max(np.abs(p12 - (p1 + p2)))), 1.0e-21)

        chi3_one = np.full((1, 1, 1), 1.0e-21, dtype=np.float64)
        for axis in range(3):
            e_axis = np.zeros((3, 1, 1, 1), dtype=np.float64)
            e_axis[axis] = 2.0e4
            out = f(e=e_axis, chi3=chi3_one, eps0=EPS0)
            for c in range(3):
                if c == axis:
                    self.assertGreater(abs(float(out[c, 0, 0, 0])), 0.0)
                else:
                    self.assertEqual(float(out[c, 0, 0, 0]), 0.0)

        case = make((2, 3, 4), 'float64', 2322, {'eps0': EPS0})
        arrays = {k: v.copy() for k, v in case.arrays.items()}
        arrays['chi3'][0, 0, 0] = 0.0
        arrays['chi3'][0, 0, 1] = -1.0e-21
        out = f(**arrays, eps0=EPS0)
        self.assertTrue(np.all(out[:, 0, 0, 0] == 0.0))
        _assert_close(self, out, cpu_reference(arrays, {'eps0': EPS0}))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            case = make((2, 3, 4), dtype, 2400, PARAMS)
            arrays, params = case.arrays, case.params
            for eps0 in (params['eps0'], 1.0, np.float64(params['eps0'])):
                out = f(**arrays, eps0=eps0)
                _assert_close(self, out,
                              cpu_reference(arrays, {'eps0': float(eps0)}))
            bad_scalars = (0, -0.1, np.nan, np.inf, -np.inf, True, False,
                           np.bool_(True), '1e-12', 1 + 2j, None)
            if dt == np.float32:
                bad_scalars = bad_scalars + (1e-99, 1e300, -1e300)
            for bad in bad_scalars:
                with self.subTest(dtype=dtype, eps0=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, eps0=bad)
            for bad in (1.0, [1.0, 2.0], None):
                with self.assertRaises((TypeError, ValueError)):
                    f(e=bad, chi3=arrays['chi3'], eps0=EPS0, backend='numpy')
            other = np.float64 if dt == np.float32 else np.float32
            for key in ('e', 'chi3'):
                value = arrays[key]
                bad_arrays = [
                    value.astype(np.int32),
                    value.astype(other),
                    value.astype(np.float16),
                    value[..., ::-1],
                    value[..., :0],
                    value[..., :-1],
                    value[None, ...],
                    (value.reshape(value.shape[0], -1) if value.ndim == 4
                     else value.reshape(-1)),
                    _unaligned_like(value),
                ]
                if key == 'e':
                    bad_arrays.append(value[:1])
                for bad in bad_arrays:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=dtype, key=key,
                                      shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified, eps0=EPS0)
        case = make((2, 3, 4), np.float32, 2401, PARAMS)
        with self.assertRaises(ValueError):
            f(**case.arrays, **case.params, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**case.arrays, **case.params,
              implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in DTYPES:
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3), (5, 3, 4),
                                           (17, 19, 23))):
                host_case = make(shape, dtype, 3000 + index, PARAMS)
                host, params = host_case.arrays, host_case.params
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
                with self.subTest(shape=shape, dtype=dtype):
                    _assert_close(self, actual, expected)
                    for key, value in device.items():
                        np.testing.assert_array_equal(cp.asnumpy(value),
                                                      before[key])
                        self.assertFalse(cp.may_share_memory(out, value))
                    if explicit is not None:
                        _assert_close(self, cp.asnumpy(explicit), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_rejects_host_arrays(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        case = make((1, 2, 3), 'float32', 3050, PARAMS)
        with self.assertRaises((TypeError, ValueError)):
            f(**case.arrays, **case.params)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        case = make((3, 3, 3), 'float32', 3060, PARAMS)
        host, params = case.arrays, case.params
        device = {k: cp.asarray(v) for k, v in host.items()}
        for key in host:
            bad_arrays = (
                cp.asarray(host[key].astype(np.int32)),
                cp.asfortranarray(cp.asarray(host[key])),
                cp.asarray(host[key][..., :0]),
            )
            for bad in bad_arrays:
                modified = dict(device)
                modified[key] = bad
                with self.subTest(key=key, shape=bad.shape, dtype=bad.dtype):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**modified, **params)


class RealShapes(unittest.TestCase):
    def test_cpu_real_shapes(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            for shape, seed in zip(CASES, SEEDS):
                with self.subTest(shape=shape, dtype=dtype):
                    case = make(shape, dtype, seed, PARAMS)
                    before = {k: v.tobytes() for k, v in case.arrays.items()}
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, cpu_reference(case.arrays, case.params))
                    for key, value in case.arrays.items():
                        self.assertEqual(value.tobytes(), before[key])

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_real_shapes(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        for dtype in DTYPES:
            for shape, seed in zip(CASES, SEEDS):
                with self.subTest(shape=shape, dtype=dtype):
                    case = make(shape, dtype, seed, PARAMS)
                    device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    out = cp.asnumpy(f(**device, **case.params))
                    _assert_close(self, out, cpu_reference(case.arrays, case.params))
