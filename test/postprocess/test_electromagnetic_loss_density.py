"""Independent vectorized CPU reference, physical checks and tests for postprocess.electromagnetic_loss_density."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from . import case_electromagnetic_loss_density as cases

OP = 'postprocess.electromagnetic_loss_density'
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
    """Independent vectorized float64 reference, cast to input dtype."""
    dtype = arrays['e'].dtype
    e = arrays['e'].astype(np.float64)
    h = arrays['h'].astype(np.float64)
    se = arrays['sigma_e'].astype(np.float64)
    sm = arrays['sigma_m'].astype(np.float64)
    electric = np.sum(se * (e[0] ** 2 + e[1] ** 2), axis=0)
    magnetic = np.sum(sm * (h[0] ** 2 + h[1] ** 2), axis=0)
    out = 0.5 * (electric + magnetic)
    return np.ascontiguousarray(out, dtype=dtype)


def physical_checks():
    """Yield analytic Case, expected pairs (both precisions)."""
    for dtype in DTYPES:
        dt = np.dtype(dtype)
        e = np.zeros((2, 3, 1, 1, 1), dtype=dt)
        h = np.zeros((2, 3, 1, 1, 1), dtype=dt)
        se = np.zeros((3, 1, 1, 1), dtype=dt)
        sm = np.zeros((3, 1, 1, 1), dtype=dt)
        e[0, 0, 0, 0, 0] = 2.0
        h[0, 1, 0, 0, 0] = 1.0
        se[0, 0, 0, 0] = 0.5
        sm[1, 0, 0, 0] = 2.0
        arrays = {'e': e, 'h': h, 'sigma_e': se, 'sigma_m': sm}
        yield (Case('loss-hand-' + dtype, arrays, {}),
               np.full((1, 1, 1), 2.0, dtype=dt))

        ei = e.copy()
        ei[0, 0, 0, 0, 0] = 0.0
        ei[1, 0, 0, 0, 0] = 2.0
        arrays = dict(arrays, e=ei)
        yield (Case('loss-pure-imaginary-' + dtype, arrays, {}),
               np.full((1, 1, 1), 2.0, dtype=dt))

        arrays = {'e': e, 'h': h,
                  'sigma_e': np.zeros_like(se), 'sigma_m': np.zeros_like(sm)}
        yield (Case('loss-zero-sigma-' + dtype, arrays, {}),
               np.zeros((1, 1, 1), dtype=dt))

        shape = (2, 3, 2)
        e4 = np.zeros((2, 3, *shape), dtype=dt)
        h4 = np.zeros((2, 3, *shape), dtype=dt)
        se4 = np.zeros((3, *shape), dtype=dt)
        sm4 = np.zeros((3, *shape), dtype=dt)
        e4[1, 2, 1, 0, 1] = -4.0
        se4[2, 1, 0, 1] = 0.25
        h4[0, 0, 1, 2, 1] = -3.0
        sm4[0, 1, 2, 1] = 2.0
        e4[0, 0, 1, 2, 0] = 8.0
        expected = np.zeros(shape, dtype=dt)
        expected[1, 0, 1] = 2.0
        expected[1, 2, 1] = 9.0
        arrays = {'e': e4, 'h': h4, 'sigma_e': se4, 'sigma_m': sm4}
        yield Case('loss-isolated-same-index-' + dtype, arrays, {}), expected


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
        self.assertTrue((case.arrays['sigma_e'] >= 0).all())
        self.assertTrue((case.arrays['sigma_m'] >= 0).all())

    def test_numpy_oracle_and_shapes(self):
        from emkernels.registry import get_operator
        shapes = list(dict.fromkeys(list(SMALL) + [
            (1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1), (4, 5, 7), (17, 19, 23)]))
        for dtype in DTYPES:
            for impl in ('default', 'numpy_roll'):
                f = get_operator(OP, 'numpy', impl)
                for index, shape in enumerate(shapes):
                    with self.subTest(dtype=dtype, impl=impl, shape=shape):
                        case = make(shape, dtype, 700 + index, PARAMS)
                        a, p = case.arrays, case.params
                        before = {k: v.copy() for k, v in a.items()}
                        expected = cpu_reference(a, p)
                        out = f(**a, **p)
                        self.assertTrue(out.flags.c_contiguous)
                        _assert_close(self, out, expected)
                        self.assertTrue(np.all(out >= 0))
                        for key, value in a.items():
                            np.testing.assert_array_equal(value, before[key])
                            self.assertFalse(np.shares_memory(out, value))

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
            a = make((4, 5, 3), dtype, 4110, PARAMS).arrays
            base = f(**a)
            self.assertTrue(np.all(base >= 0))
            zero = np.zeros_like(a['sigma_e'])
            q_e = f(e=a['e'], h=a['h'], sigma_e=a['sigma_e'], sigma_m=zero)
            q_m = f(e=a['e'], h=a['h'], sigma_e=np.zeros_like(a['sigma_m']), sigma_m=a['sigma_m'])
            np.testing.assert_allclose(base, q_e + q_m, rtol=tol, atol=tol)
            se2 = (2.0 * a['sigma_e']).astype(dt)
            q_e2 = f(e=a['e'], h=a['h'], sigma_e=se2, sigma_m=zero)
            np.testing.assert_allclose(q_e2, 2.0 * q_e, rtol=tol, atol=tol)
            psi = 0.37
            c, s = np.cos(psi), np.sin(psi)
            er = a['e'][0].astype(np.float64)
            ei = a['e'][1].astype(np.float64)
            rot_e = np.stack((c * er - s * ei, s * er + c * ei), axis=0).astype(dt)
            q_rot = f(e=rot_e, h=a['h'], sigma_e=a['sigma_e'], sigma_m=a['sigma_m'])
            np.testing.assert_allclose(q_rot, base, rtol=tol, atol=tol)
            swap_e = np.stack((a['e'][1], a['e'][0]), axis=0)
            q_swap = f(e=swap_e, h=a['h'], sigma_e=a['sigma_e'], sigma_m=a['sigma_m'])
            np.testing.assert_allclose(q_swap, base, rtol=tol, atol=tol)
            s_split = (a['sigma_e'] * 0.5).astype(dt)
            q_split = f(e=a['e'], h=a['h'], sigma_e=s_split, sigma_m=zero)
            np.testing.assert_allclose(2.0 * q_split, q_e, rtol=tol, atol=tol)

    def test_contract_numpy(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            other = np.float64 if dt == np.float32 else np.float32
            a = make((3, 4, 2), dtype, 5100, PARAMS).arrays
            shape = (3, 4, 2)
            for key in a:
                v = a[key]
                bad_values = [
                    v.astype(np.int32), v.astype(np.float16),
                    v.astype(np.complex64), v.astype(other),
                    v[..., ::-1], np.asfortranarray(v), v[None, ...],
                    v.reshape(-1), _unaligned_like(v),
                ]
                for bad in bad_values:
                    with self.subTest(key=key, dtype=dtype, shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**dict(a, **{key: bad}))
            for key in ('e', 'h'):
                v = a[key]
                for bad in (np.zeros((3, *shape), dtype=dt),
                            np.zeros((2, 2, *shape), dtype=dt),
                            np.zeros((2, 3, 0, shape[1], shape[2]), dtype=dt)):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**dict(a, **{key: bad}))
            for key in ('sigma_e', 'sigma_m'):
                for bad in (np.zeros(shape, dtype=dt),
                            np.zeros((2, 3, *shape), dtype=dt),
                            np.zeros((3, shape[0], 0, shape[2]), dtype=dt)):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**dict(a, **{key: bad}))
            with self.assertRaises((TypeError, ValueError)):
                f(e=None, h=a['h'], sigma_e=a['sigma_e'], sigma_m=a['sigma_m'])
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
                        before = {k: v.copy() for k, v in case.arrays.items()}
                        with stream:
                            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                            out = f(**device, **case.params)
                        stream.synchronize()
                        self.assertTrue(out.flags.c_contiguous)
                        _assert_close(self, out, expected)
                        for key, value in device.items():
                            np.testing.assert_array_equal(value.get(), before[key])
                            self.assertFalse(bool(cp.may_share_memory(out, value)))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        a = make((3, 3, 3), 'float32', 9201, PARAMS).arrays
        device = {k: cp.asarray(v) for k, v in a.items()}
        for key in device:
            bad_values = (
                cp.asarray(a[key].astype(np.int32)),
                cp.asarray(a[key].astype(np.float64)),
                cp.asfortranarray(device[key]),
                device[key][..., :0],
            )
            for bad in bad_values:
                with self.subTest(key=key, shape=bad.shape):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**dict(device, **{key: bad}))
        with self.assertRaises(ValueError):
            f(**device, backend='cuda', implementation='numpy_roll')


if __name__ == '__main__':
    unittest.main()
