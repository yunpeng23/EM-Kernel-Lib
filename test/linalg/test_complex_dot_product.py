"""Independent CPU reference, physical checks and contract tests for linalg.complex_dot_product."""
import os
import unittest

import numpy as np

from ... import get_operator, linalg, list_implementations, list_operators
from .case_complex_dot_product import CASES, DTYPES, PARAMS, SMALL, make

OP = 'linalg.complex_dot_product'


def cpu_reference(arrays, params):
    x = np.asarray(arrays['x'])
    y = np.asarray(arrays['y'])
    xr = x.real.astype(np.float64, copy=False)
    xi = x.imag.astype(np.float64, copy=False)
    yr = y.real.astype(np.float64, copy=False)
    yi = y.imag.astype(np.float64, copy=False)
    re = np.sum(xr * yr + xi * yi, dtype=np.float64)
    im = np.sum(xr * yi - xi * yr, dtype=np.float64)
    return np.array([complex(re, im)], dtype=x.dtype)


def physical_checks():
    case = make((2,), 'complex128', 201, PARAMS)
    case.name = 'conj-first-example'
    case.arrays['x'][:] = np.array([1j, 2 + 0j], dtype=np.complex128)
    case.arrays['y'][:] = np.array([1 + 0j, 1j], dtype=np.complex128)
    yield case, np.array([1j], dtype=np.complex128)

    case = make((1,), 'complex128', 202, PARAMS)
    case.name = 'conj-first-single'
    case.arrays['x'][:] = np.array([1j], dtype=np.complex128)
    case.arrays['y'][:] = np.array([1 + 0j], dtype=np.complex128)
    yield case, np.array([-1j], dtype=np.complex128)

    case = make((1,), 'complex128', 203, PARAMS)
    case.name = 'conj-second-single'
    case.arrays['x'][:] = np.array([1 + 0j], dtype=np.complex128)
    case.arrays['y'][:] = np.array([1j], dtype=np.complex128)
    yield case, np.array([1j], dtype=np.complex128)

    case = make((2,), 'complex128', 204, PARAMS)
    case.name = 'orthogonal'
    case.arrays['x'][:] = np.array([1 + 0j, 1j], dtype=np.complex128)
    case.arrays['y'][:] = np.array([1j, 1 + 0j], dtype=np.complex128)
    yield case, np.array([0j], dtype=np.complex128)

    case = make((2,), 'complex128', 205, PARAMS)
    case.name = 'hermitian-square'
    v = np.array([3 + 4j, 1 - 2j], dtype=np.complex128)
    case.arrays['x'][:] = v
    case.arrays['y'][:] = v
    yield case, np.array([30 + 0j], dtype=np.complex128)

    case = make((2,), 'complex64', 206, PARAMS)
    case.name = 'complex64-square'
    v64 = np.array([1 + 1j, 0 + 0j], dtype=np.complex64)
    case.arrays['x'][:] = v64
    case.arrays['y'][:] = v64
    yield case, np.array([2 + 0j], dtype=np.complex64)


class ComplexDotProductTests(unittest.TestCase):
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

    def test_registered_calls(self):
        self.assertIn(OP, list_operators('linalg'))
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        for shape in SMALL + [(2,), (4096,)]:
            for name, tol in (('complex64', 3e-5), ('complex128', 2e-12)):
                case = make(shape, name, 719, PARAMS)
                x, y = case.arrays['x'], case.arrays['y']
                bx, by = x.copy(), y.copy()
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(expected.shape, (1,))
                for key in list_implementations(OP, 'numpy'):
                    out = get_operator(OP, 'numpy', key)(**case.arrays, **case.params)
                    self.assertEqual(out.shape, (1,))
                    self.assertEqual(out.dtype, expected.dtype)
                    self.assertFalse(np.shares_memory(out, x))
                    self.assertFalse(np.shares_memory(out, y))
                    np.testing.assert_array_equal(x, bx)
                    np.testing.assert_array_equal(y, by)
                    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_real_cases(self):
        for i, shape in enumerate(CASES):
            for name, tol in (('complex64', 3e-5), ('complex128', 2e-12)):
                case = make(shape, name, 20270131 + i, PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(expected.shape, (1,))
                out = get_operator(OP, 'numpy')(**case.arrays, **case.params)
                self.assertEqual(out.shape, expected.shape)
                self.assertEqual(out.dtype, expected.dtype)
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_physical_checks(self):
        fn = get_operator(OP, 'numpy')
        count = 0
        for case, expected in physical_checks():
            count += 1
            out = fn(**case.arrays, **case.params)
            self.assertEqual(out.shape, expected.shape)
            self.assertEqual(out.dtype, expected.dtype)
            tol = 3e-5 if expected.dtype == np.complex64 else 2e-12
            np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
        self.assertGreaterEqual(count, 3)

    def test_public_interface(self):
        call = linalg.complex_dot_product
        x = np.array([1j, 2 + 0j], dtype=np.complex64)
        y = np.array([1 + 0j, 1j], dtype=np.complex64)
        out = call(x, y)
        self.assertEqual(out.shape, (1,))
        self.assertEqual(out.dtype, np.complex64)
        np.testing.assert_allclose(out, [1j], rtol=3e-5, atol=3e-5)
        out64 = call(x.astype(np.complex128), y.astype(np.complex128))
        self.assertEqual(out64.shape, (1,))
        self.assertEqual(out64.dtype, np.complex128)
        np.testing.assert_allclose(out64, [1j], rtol=2e-12, atol=2e-12)

    def test_contract(self):
        fn = get_operator(OP, 'numpy')
        case = make((17,), 'complex64', 14, PARAMS)
        x, y = case.arrays['x'], case.arrays['y']
        for bx, by in ((x.astype(np.float32), y),
                       (x, y.astype(np.float32)),
                       (x, y.astype(np.complex128)),
                       (x, y[::-1]),
                       (x[:0], y[:0]),
                       (x, y[:16]),
                       (x.reshape(1, 17), y.reshape(1, 17)),
                       (x, list(y))):
            with self.assertRaises((TypeError, ValueError)):
                fn(x=bx, y=by)
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')
        with self.assertRaises(ValueError):
            linalg.complex_dot_product(x, y, backend='bogus')
        with self.assertRaises(ValueError):
            linalg.complex_dot_product(x, y, implementation='bogus')
        with self.assertRaises(ValueError):
            get_operator('linalg.unknown')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        fn = get_operator(OP, 'cuda')
        x = cp.asarray(np.array([1j, 2 + 0j], dtype=np.complex64))
        y = cp.asarray(np.array([1 + 0j, 1j], dtype=np.complex64))
        out = fn(x=x, y=y)
        self.assertEqual(out.shape, (1,))
        self.assertEqual(out.dtype, np.complex64)
        np.testing.assert_allclose(cp.asnumpy(out), [1j], rtol=3e-5, atol=3e-5)
        with self.assertRaises((TypeError, ValueError)):
            fn(x=x, y=y.astype(cp.complex128))
        with self.assertRaises((TypeError, ValueError)):
            fn(x=cp.zeros(4, dtype=cp.float32), y=cp.zeros(4, dtype=cp.float32))
        with self.assertRaises((TypeError, ValueError)):
            fn(x=x, y=y[::-1])
