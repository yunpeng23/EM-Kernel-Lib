"""Independent vectorized CPU reference, physical checks and tests for postprocess.field_magnitude_phase."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from . import case_field_magnitude_phase as cases

OP = 'postprocess.field_magnitude_phase'
CASES = cases.CASES
DTYPES = cases.DTYPES
PARAMS = cases.PARAMS
SMALL = cases.SMALL
make = cases.make
TOL = {np.dtype('float32'): 3e-5, np.dtype('float64'): 2e-12}


def _tol(dtype):
    return TOL[np.dtype(dtype)]


def _assert_close(test, actual, expected):
    arr = actual.get() if hasattr(actual, 'get') else np.asarray(actual)
    exp = np.asarray(expected)
    tol = _tol(exp.dtype)
    test.assertEqual(arr.shape, exp.shape)
    test.assertEqual(np.dtype(arr.dtype), np.dtype(exp.dtype))
    test.assertTrue(bool(np.isfinite(arr).all()))
    np.testing.assert_allclose(arr, exp, rtol=tol, atol=tol)


def _unaligned_like(value):
    raw = np.empty(value.nbytes + 1, dtype=np.uint8)
    arr = raw[1:].view(value.dtype).reshape(value.shape)
    arr[...] = value
    return arr


def cpu_reference(arrays, params):
    """Independent vectorized float64 reference, same shape and dtype as expected."""
    u = arrays['u']
    dtype = u.dtype
    ur = u[0].astype(np.float64)
    ui = u[1].astype(np.float64)
    magnitude = np.hypot(ur, ui)
    phase = np.where((ur == 0.0) & (ui == 0.0), 0.0, np.arctan2(ui, ur))
    out = np.stack((magnitude, phase), axis=0)
    return np.ascontiguousarray(out, dtype=dtype)


def _polar_case(name, pairs, dtype):
    dt = np.dtype(dtype)
    n = len(pairs)
    u = np.zeros((2, n, 1, 1), dtype=dt)
    expected = np.zeros((2, n, 1, 1), dtype=dt)
    for i, ((re, im), (mag, ph)) in enumerate(pairs):
        u[0, i, 0, 0] = re
        u[1, i, 0, 0] = im
        expected[0, i, 0, 0] = mag
        expected[1, i, 0, 0] = ph
    return Case(name, {'u': u}, {}), expected


def physical_checks():
    """Yield analytic Case, expected pairs including signed-zero and origin rules."""
    sqrt2 = float(np.sqrt(2.0))
    pi = float(np.pi)
    a34 = 0.9272952180016122
    for dtype in DTYPES:
        tag = '-' + dtype
        yield _polar_case('mag-phase-3-4' + tag, [((3.0, 4.0), (5.0, a34))], dtype)
        yield _polar_case('mag-phase-neg-real-pos0' + tag,
                          [((-1.0, 0.0), (1.0, pi))], dtype)
        yield _polar_case('mag-phase-neg-real-neg0' + tag,
                          [((-1.0, -0.0), (1.0, -pi))], dtype)
        yield _polar_case('mag-phase-origin-pos' + tag,
                          [((0.0, 0.0), (0.0, 0.0))], dtype)
        yield _polar_case('mag-phase-origin-neg0' + tag,
                          [((-0.0, -0.0), (0.0, 0.0))], dtype)
        grid = [
            ((3.0, 4.0), (5.0, a34)),
            ((-1.0, 0.0), (1.0, pi)),
            ((0.0, -1.0), (1.0, -pi / 2.0)),
            ((-1.0, -1.0), (sqrt2, -0.75 * pi)),
            ((0.0, 0.0), (0.0, 0.0)),
            ((1.0, 1.0), (sqrt2, 0.25 * pi)),
        ]
        yield _polar_case('mag-phase-grid' + tag, grid, dtype)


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

class LocalTests(unittest.TestCase):
    def test_case_metadata(self):
        self.assertIsInstance(CASES, list)
        self.assertEqual(len(CASES), 3)
        self.assertTrue(all(isinstance(s, tuple) and len(s) == 3 and all(n >= 1 for n in s)
                            for s in CASES))
        self.assertEqual(len(SMALL), 3)
        self.assertEqual(DTYPES, ('float32', 'float64'))
        self.assertIsInstance(PARAMS, dict)
        json.dumps(PARAMS)
        for dtype in DTYPES:
            case = make(SMALL[1], dtype, 1234, PARAMS)
            self.assertIsInstance(case, Case)
            self.assertEqual(case.params, PARAMS)
            for value in case.arrays.values():
                self.assertEqual(value.dtype, np.dtype(dtype))
                self.assertTrue(value.flags.c_contiguous)
                self.assertTrue(np.isfinite(value).all())

    def test_numpy_oracle_and_shapes(self):
        from emkernels.registry import get_operator
        shapes = list(dict.fromkeys(list(SMALL) + [
            (1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1), (4, 5, 7), (17, 19, 23)]))
        for dtype in DTYPES:
            for impl in ('default', 'numpy_roll'):
                f = get_operator(OP, 'numpy', impl)
                for index, shape in enumerate(shapes):
                    with self.subTest(dtype=dtype, impl=impl, shape=shape):
                        case = make(shape, dtype, 730 + index, PARAMS)
                        a, p = case.arrays, case.params
                        before = a['u'].copy()
                        expected = cpu_reference(a, p)
                        out = f(**a, **p)
                        self.assertTrue(out.flags.c_contiguous)
                        _assert_close(self, out, expected)
                        self.assertTrue(np.all(out[0] >= 0))
                        np.testing.assert_array_equal(a['u'], before)
                        self.assertFalse(np.shares_memory(out, a['u']))

    def test_numpy_real_shapes(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            for index, shape in enumerate(CASES):
                with self.subTest(dtype=dtype, shape=shape):
                    case = make(shape, dtype, 20270101 + index, PARAMS)
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, cpu_reference(case.arrays, case.params))

    def test_physical_reference_consistency(self):
        seen = 0
        for case, expected in physical_checks():
            seen += 1
            ref = cpu_reference(case.arrays, case.params)
            self.assertEqual(ref.dtype, expected.dtype)
            _assert_close(self, ref, expected)
        self.assertGreaterEqual(seen, 4)

    def test_physical_checks_numpy(self):
        from emkernels.registry import get_operator
        for impl in ('default', 'numpy_roll'):
            f = get_operator(OP, 'numpy', impl)
            for case, expected in physical_checks():
                with self.subTest(impl=impl, case=case.name):
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, expected)
    def test_identities(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            tol = _tol(dtype)
            a = make((5, 6, 4), dtype, 4210, PARAMS).arrays
            base = f(u=a['u'])
            self.assertTrue(np.all(base[0] >= 0))
            self.assertTrue(np.all(base[1] >= -np.pi - tol))
            self.assertTrue(np.all(base[1] <= np.pi + tol))
            away = np.abs(base[1]) < (np.pi - 0.2)
            u_conj = np.stack((a['u'][0], -a['u'][1]), axis=0)
            c_out = f(u=u_conj)
            np.testing.assert_allclose(c_out[0], base[0], rtol=tol, atol=tol)
            np.testing.assert_allclose(c_out[1][away], -base[1][away], rtol=tol, atol=tol)
            scaled = f(u=(2.0 * a['u']).astype(dt))
            np.testing.assert_allclose(scaled[0], 2.0 * base[0], rtol=tol, atol=tol)
            np.testing.assert_allclose(scaled[1][away], base[1][away], rtol=tol, atol=tol)
            ur = base[0] * np.cos(base[1])
            ui = base[0] * np.sin(base[1])
            np.testing.assert_allclose(ur, a['u'][0], rtol=tol, atol=tol)
            np.testing.assert_allclose(ui, a['u'][1], rtol=tol, atol=tol)
            # Direct import entry matches registry entry.
            from emkernels.ops.postprocess.field_magnitude_phase import field_magnitude_phase as direct
            direct_out = direct(u=a['u'], backend='numpy')
            np.testing.assert_allclose(direct_out, base, rtol=tol, atol=tol)

    def test_contract_numpy(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            other = np.float64 if dt == np.float32 else np.float32
            a = make((3, 4, 2), dtype, 5300, PARAMS).arrays
            u = a['u']
            cast = u.astype(other)
            _assert_close(self, f(u=cast), cpu_reference({"u": cast}, PARAMS))
            bad_values = [
                u.astype(np.int32), u.astype(np.float16), u.astype(np.complex64),
                u.astype(np.uint32), u[..., ::-1], np.asfortranarray(u), u[None, ...],
                u.reshape(-1), u[:1], np.zeros((3, 3, 4, 2), dtype=dt),
                np.zeros((1, 3, 4, 2), dtype=dt), np.zeros((3, 4, 2), dtype=dt),
                np.zeros((2, 0, 4, 2), dtype=dt), _unaligned_like(u),
            ]
            for bad in bad_values:
                with self.subTest(dtype=dtype, shape=np.shape(bad)):
                    with self.assertRaises((TypeError, ValueError)):
                        f(u=bad)
            with self.assertRaises((TypeError, ValueError)):
                f(u=None)
            base = dict(a)
        with self.assertRaises(ValueError):
            f(**base, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**base, implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_physical_checks(self):
        import cupy as cp
        from emkernels.registry import get_operator
        stream = cp.cuda.Stream(non_blocking=True)
        for impl in ('default', 'cuda_b256'):
            f = get_operator(OP, 'cuda', impl)
            for case, expected in physical_checks():
                with stream:
                    device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    out = f(**device, **case.params)
                stream.synchronize()
                with self.subTest(impl=impl, case=case.name):
                    _assert_close(self, out, expected)
                    for value in device.values():
                        self.assertFalse(bool(cp.may_share_memory(out, value)))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_rejects_host_arrays(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        case = make((2, 3, 4), 'float32', 9182, PARAMS)
        with self.assertRaises((TypeError, ValueError)):
            f(**case.arrays, **case.params)
    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        stream = cp.cuda.Stream(non_blocking=True)
        for dtype in DTYPES:
            for impl in ('default', 'cuda_b256'):
                f = get_operator(OP, 'cuda', impl)
                for index, shape in enumerate(list(SMALL) + list(CASES)):
                    with self.subTest(dtype=dtype, impl=impl, shape=shape):
                        case = make(shape, dtype, 20270101 + index, PARAMS)
                        expected = cpu_reference(case.arrays, case.params)
                        before = case.arrays['u'].copy()
                        with stream:
                            device = {'u': cp.asarray(case.arrays['u'])}
                            out = f(**device, **case.params)
                        stream.synchronize()
                        self.assertTrue(out.flags.c_contiguous)
                        _assert_close(self, out, expected)
                        np.testing.assert_array_equal(device['u'].get(), before)
                        self.assertFalse(bool(cp.may_share_memory(out, device['u'])))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        a = make((3, 3, 3), 'float32', 9301, PARAMS).arrays
        u = cp.asarray(a['u'])
        cast = a["u"].astype(np.float64)
        _assert_close(self, f(u=cp.asarray(cast)).get(), cpu_reference({"u":cast}, PARAMS))
        bad_values = (
            cp.asarray(a['u'].astype(np.int32)),
            cp.asarray(a['u'].astype(np.float16)),
            cp.asfortranarray(u),
            u[..., :0],
            cp.zeros((3, 3, 3, 3), dtype=cp.float32),
        )
        for bad in bad_values:
            with self.subTest(shape=bad.shape):
                with self.assertRaises((TypeError, ValueError)):
                    f(u=bad)
        with self.assertRaises(ValueError):
            f(u=u, backend='cuda', implementation='numpy_roll')


if __name__ == '__main__':
    unittest.main()
