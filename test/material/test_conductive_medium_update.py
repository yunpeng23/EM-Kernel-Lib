"""Independent double-precision reference and physical limit checks."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels.test.material.case_conductive_medium_update import CASES, DTYPES, PARAMS, SMALL, make

OP = 'material.conductive_medium_update'
SEEDS = (20270150, 20270151, 20270152)
EPS0 = 8.8541878128e-12


def cpu_reference(arrays, params):
    """Independent vectorized float64 reference, cast to input dtype."""
    e = np.asarray(arrays['e'], dtype=np.float64)
    sigma = np.asarray(arrays['sigma'], dtype=np.float64)
    out = np.stack((sigma * e[0], sigma * e[1], sigma * e[2]), axis=0)
    return np.ascontiguousarray(out, dtype=arrays['e'].dtype)


def physical_checks():
    """Yield analytic/limit Case, expected pairs with matching shape and dtype."""
    e = np.array([1.0, -2.0, 0.5], dtype=np.float64).reshape(3, 1, 1, 1)
    sigma = np.array([0.5], dtype=np.float64).reshape(1, 1, 1)
    expected = np.array([0.5, -1.0, 0.25],
                        dtype=np.float64).reshape(3, 1, 1, 1)
    yield (Case('conductive-hand', {'e': e, 'sigma': sigma}, {}),
           expected)

    shape = (2, 3, 2)
    rng = np.random.default_rng(111)
    e = rng.uniform(-1.0, 1.0, (3, *shape))
    sigma = np.zeros(shape, dtype=np.float64)
    yield (Case('conductive-zero-sigma', {'e': e, 'sigma': sigma}, {}),
           np.zeros((3, *shape), dtype=np.float64))

    shape = (2, 2, 3)
    e = np.zeros((3, *shape), dtype=np.float64)
    sigma = rng.uniform(0.0, 0.5, shape)
    yield (Case('conductive-zero-field', {'e': e, 'sigma': sigma}, {}),
           np.zeros((3, *shape), dtype=np.float64))

    shape = (2, 2, 2)
    e = np.zeros((3, *shape), dtype=np.float64)
    sigma = np.zeros(shape, dtype=np.float64)
    expected = np.zeros((3, *shape), dtype=np.float64)
    e[:, 0, 0, 0] = (1.0, -2.0, 0.5)
    sigma[0, 0, 0] = 0.5
    expected[:, 0, 0, 0] = (0.5, -1.0, 0.25)
    e[:, 1, 0, 1] = (2.0, 1.0, -1.0)
    sigma[1, 0, 1] = 0.25
    expected[:, 1, 0, 1] = (0.5, 0.25, -0.25)
    yield (Case('conductive-spatial', {'e': e, 'sigma': sigma}, {}),
           expected)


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
            case = make((2, 3, 4), dtype, 2310, PARAMS)
            arrays, params = case.arrays, case.params
            base = f(**arrays, **params)
            alpha = 1.5
            scaled_e = (arrays['e'].astype(np.float64) * alpha).astype(dt)
            out = f(e=scaled_e, sigma=arrays['sigma'], **params)
            expected = (base.astype(np.float64) * alpha).astype(dt)
            _assert_close(self, out, expected)
            out_neg = f(e=(-arrays['e']), sigma=arrays['sigma'], **params)
            _assert_close(self, out_neg, np.ascontiguousarray(-base))

            scaled_s = (arrays['sigma'].astype(np.float64) * 2.0).astype(dt)
            out_s = f(e=arrays['e'], sigma=scaled_s, **params)
            expected_s = (base.astype(np.float64) * 2.0).astype(dt)
            _assert_close(self, out_s, expected_s)

            modified = {k: v.copy() for k, v in arrays.items()}
            modified['e'][0] = (
                modified['e'][0].astype(np.float64) * 2.0).astype(dt)
            out_m = f(**modified, **params)
            self.assertFalse(np.array_equal(out_m[0], base[0]))
            self.assertTrue(np.array_equal(out_m[1], base[1]))
            self.assertTrue(np.array_equal(out_m[2], base[2]))

            zero_s = np.zeros_like(arrays['sigma'])
            out = f(e=arrays['e'], sigma=zero_s, **params)
            self.assertTrue(np.all(out == 0))
            zero_e = np.zeros_like(arrays['e'])
            out = f(e=zero_e, sigma=arrays['sigma'], **params)
            self.assertTrue(np.all(out == 0))
            again = f(**arrays, **params)
            self.assertTrue(np.array_equal(again, base))

            e64 = arrays['e'].astype(np.float64)
            s64 = arrays['sigma'].astype(np.float64)
            j64 = base.astype(np.float64)
            dot = np.sum(j64 * e64, axis=0)
            power = s64 * np.sum(e64 * e64, axis=0)
            self.assertTrue(np.all(power >= 0.0))
            _assert_close(self, dot.astype(dt), power.astype(dt))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            case = make((2, 3, 4), dtype, 2400, PARAMS)
            arrays, params = case.arrays, case.params
            other = np.float64 if dt == np.float32 else np.float32
            for key in ('e', 'sigma'):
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
                            f(**modified)
            for bad in (1.0, [1.0, 2.0], None):
                with self.assertRaises((TypeError, ValueError)):
                    f(e=bad, sigma=arrays['sigma'], backend='numpy')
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
