"""Independent CPU reference, physical checks and contract tests for linalg.complex_vector_norm."""
import os
import unittest

import numpy as np

from ... import get_operator, linalg, list_implementations, list_operators
from .case_complex_vector_norm import CASES, DTYPES, PARAMS, SMALL, make

OP = 'linalg.complex_vector_norm'


def cpu_reference(arrays, params):
    x = np.asarray(arrays['x'])
    real = np.float32 if x.dtype == np.complex64 else np.float64
    xr = x.real.astype(np.float64, copy=False)
    xi = x.imag.astype(np.float64, copy=False)
    total = np.sum(xr * xr + xi * xi, dtype=np.float64)
    return np.array([np.sqrt(total)], dtype=real)


def physical_checks():
    case = make((2,), 'complex128', 101, PARAMS)
    case.name = 'exact-3-4i'
    case.arrays['x'][:] = np.array([3 + 4j, 0], dtype=np.complex128)
    yield case, np.array([5.0], dtype=np.float64)

    case = make((2,), 'complex128', 102, PARAMS)
    case.name = 'exact-imag-unit'
    case.arrays['x'][:] = np.array([1j, 1 + 0j], dtype=np.complex128)
    yield case, np.array([np.sqrt(2.0)], dtype=np.float64)

    case = make((4,), 'complex128', 103, PARAMS)
    case.name = 'zero-vector'
    case.arrays['x'][:] = 0
    yield case, np.array([0.0], dtype=np.float64)

    case = make((5,), 'complex64', 104, PARAMS)
    case.name = 'phase-invariance'
    base = np.array([1 + 2j, -3 + 4j, 5 + 0j, -1j, 2 + 0.5j], dtype=np.complex64)
    alpha = np.complex64(2 - 3j)
    case.arrays['x'][:] = alpha * base
    br = base.real.astype(np.float64)
    bi = base.imag.astype(np.float64)
    expected = np.array([abs(complex(alpha)) * np.sqrt(np.sum(br * br + bi * bi))], dtype=np.float32)
    yield case, expected


class ComplexVectorNormTests(unittest.TestCase):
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
                x = case.arrays['x']
                before = x.copy()
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(expected.shape, (1,))
                for key in list_implementations(OP, 'numpy'):
                    out = get_operator(OP, 'numpy', key)(**case.arrays, **case.params)
                    self.assertEqual(out.shape, (1,))
                    self.assertEqual(out.dtype, expected.dtype)
                    self.assertFalse(np.shares_memory(out, x))
                    np.testing.assert_array_equal(x, before)
                    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_real_cases(self):
        for i, shape in enumerate(CASES):
            for name, tol in (('complex64', 3e-5), ('complex128', 2e-12)):
                case = make(shape, name, 20270141 + i, PARAMS)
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
            tol = 3e-5 if expected.dtype == np.float32 else 2e-12
            np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
        self.assertGreaterEqual(count, 3)

    def test_public_interface(self):
        call = linalg.complex_vector_norm
        x = np.array([3 + 4j, 0], dtype=np.complex64)
        out = call(x)
        self.assertEqual(out.shape, (1,))
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, [5.0], rtol=3e-5, atol=3e-5)
        out64 = call(x.astype(np.complex128))
        self.assertEqual(out64.shape, (1,))
        self.assertEqual(out64.dtype, np.float64)
        np.testing.assert_allclose(out64, [5.0], rtol=2e-12, atol=2e-12)

    def test_contract(self):
        fn = get_operator(OP, 'numpy')
        case = make((17,), 'complex64', 14, PARAMS)
        x = case.arrays['x']
        for bad in (x.astype(np.float32), x.astype(np.int32), x[::2], x[:0],
                    x.reshape(1, 17), [1 + 0j, 2 + 0j]):
            with self.assertRaises((TypeError, ValueError)):
                fn(x=bad)
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')
        with self.assertRaises(ValueError):
            linalg.complex_vector_norm(x, backend='bogus')
        with self.assertRaises(ValueError):
            linalg.complex_vector_norm(x, implementation='bogus')
        with self.assertRaises(ValueError):
            get_operator('linalg.unknown')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        fn = get_operator(OP, 'cuda')
        x = cp.asarray(np.array([3 + 4j, 0], dtype=np.complex64))
        out = fn(x=x)
        self.assertEqual(out.shape, (1,))
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(float(cp.asnumpy(out)[0]), 5.0)
        with self.assertRaises((TypeError, ValueError)):
            fn(x=cp.zeros(4, dtype=cp.float32))
        with self.assertRaises((TypeError, ValueError)):
            fn(x=cp.zeros(4, dtype=cp.complex64)[::2])
