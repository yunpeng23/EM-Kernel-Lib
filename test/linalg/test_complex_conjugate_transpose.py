"""Independent CPU reference, physics checks and API tests for linalg.complex_conjugate_transpose."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_complex_conjugate_transpose import CASES, DTYPES, PARAMS, SMALL, make

OP = "linalg.complex_conjugate_transpose"


def _tol(dtype):
    return 3e-5 if np.dtype(dtype) == np.complex64 else 2e-12


def cpu_reference(arrays, params):
    matrix = arrays["A"]
    out = np.empty((matrix.shape[1], matrix.shape[0]), dtype=matrix.dtype)
    out.real = matrix.real.T
    out.imag = -matrix.imag.T
    return out


def physical_checks():
    a = np.array([[1 + 1j, 2 + 0j], [0 + 3j, 4 - 1j]], dtype=np.complex128)
    b = np.array([[1 - 1j, -3j], [2 + 0j, 4 + 1j]], dtype=np.complex128)
    yield Case("conj-transpose-2x2", {"A": a}, {}), b
    a = np.array([[1 + 2j, 3 + 4j, 5 + 6j],
                  [7 + 8j, 9 + 10j, 11 + 12j]], dtype=np.complex128)
    b = np.array([[1 - 2j, 7 - 8j], [3 - 4j, 9 - 10j],
                  [5 - 6j, 11 - 12j]], dtype=np.complex128)
    yield Case("conj-transpose-2x3", {"A": a}, {}), b
    a = np.array([[0 + 1j, 0 + 2j], [0 + 3j, 0 + 4j]], dtype=np.complex128)
    b = np.array([[0 - 1j, 0 - 3j], [0 - 2j, 0 - 4j]], dtype=np.complex128)
    yield Case("conj-transpose-pure-imaginary", {"A": a}, {}), b


class OperatorTest(unittest.TestCase):
    def run_backend(self, backend):
        from emkernels.registry.candidates import candidates
        from emkernels.test.validation import validate

        class Adapter:
            name = backend
            xp = np

            def prepare(self, arrays):
                return {k: self.xp.asarray(v) for k, v in arrays.items()}

            def to_host(self, value):
                return value if self.xp is np else value.get()

            def sync(self):
                if self.xp is not np:
                    self.xp.cuda.get_current_stream().synchronize()

        device = Adapter()
        if backend == "cuda":
            import cupy as cp
            device.xp = cp
        for candidate in candidates(OP, device):
            validate(candidate, OP, device)

    def test_numpy(self):
        self.run_backend("numpy")

    @unittest.skipUnless(os.getenv("EM_KERNEL_TEST_CUDA") == "1", "requires NVIDIA")
    def test_cuda(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            self.run_backend("cuda")


class LocalTests(unittest.TestCase):
    def _check_case(self, f, case, expected, tol):
        arrays = case.arrays
        snapshots = {k: np.array(v, copy=True) for k, v in arrays.items()}
        out = f(**arrays, **case.params)
        self.assertEqual(out.shape, expected.shape)
        self.assertEqual(out.dtype, expected.dtype)
        self.assertTrue(out.flags.c_contiguous)
        self.assertTrue(np.isfinite(out).all())
        for key, value in arrays.items():
            self.assertFalse(np.shares_memory(out, value))
            np.testing.assert_array_equal(value, snapshots[key])
        np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_numpy_reference(self):
        f = get_operator(OP, "numpy")
        for dtype in DTYPES:
            tol = _tol(dtype)
            for shape in SMALL:
                case = make(shape, dtype, 17, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(expected.dtype, np.dtype(dtype))
                self._check_case(f, case, expected, tol)
        for case, expected in physical_checks():
            self._check_case(f, case, expected, 2e-12)

    def test_workload_shapes(self):
        f = get_operator(OP, "numpy")
        for dtype in DTYPES:
            tol = _tol(dtype)
            for shape in CASES:
                case = make(shape, dtype, 2027, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                out = f(**case.arrays, **case.params)
                self.assertEqual(out.shape, expected.shape)
                self.assertEqual(out.dtype, expected.dtype)
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    @unittest.skipUnless(os.getenv("EM_KERNEL_TEST_CUDA") == "1", "requires NVIDIA")
    def test_cuda_backend(self):
        import cupy as cp
        stream = cp.cuda.Stream(non_blocking=True)
        for dtype in DTYPES:
            tol = _tol(dtype)
            for shape in SMALL:
                case = make(shape, dtype, 23, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    snapshots = {k: v.copy() for k, v in arrays.items()}
                    for key in ("default", *list_implementations(OP, "cuda")):
                        out = get_operator(OP, "cuda", key)(**arrays, **case.params)
                        stream.synchronize()
                        self.assertEqual(out.shape, expected.shape)
                        self.assertEqual(out.dtype, expected.dtype)
                        self.assertTrue(out.flags.c_contiguous)
                        self.assertFalse(any(cp.may_share_memory(out, v) for v in arrays.values()))
                        np.testing.assert_allclose(out.get(), expected, rtol=tol, atol=tol)
                        for name in arrays:
                            np.testing.assert_array_equal(arrays[name].get(), snapshots[name].get())

    def test_contract(self):
        f = get_operator(OP, "numpy")
        case = make(SMALL[0], "complex64", 14, dict(PARAMS))
        matrix = case.arrays["A"]
        out = f(**case.arrays, **case.params)
        self.assertFalse(np.shares_memory(out, matrix))
        bad_values = [matrix.astype(np.float32), matrix.astype(np.float64),
                      matrix.real.copy(), matrix.ravel(), matrix[None, :, :],
                      np.empty((0, 3), dtype=matrix.dtype),
                      np.empty((3, 0), dtype=matrix.dtype),
                      matrix.T, matrix[:, ::-1]]
        raw = np.empty(matrix.nbytes + 1, dtype=np.uint8)
        bad_values.append(raw[1:].view(matrix.dtype).reshape(matrix.shape))
        for bad in bad_values:
            with self.assertRaises((TypeError, ValueError)):
                f(A=bad)
        with self.assertRaises(ValueError):
            f(A=matrix, backend="cpu")
        with self.assertRaises(ValueError):
            f(A=matrix, backend="numpy", implementation="missing")
        with self.assertRaises(ValueError):
            f(A=matrix, backend="numpy", implementation="cuda_b256")
        with self.assertRaises(ValueError):
            get_operator(OP, "numpy", "missing")

    def test_identities(self):
        from ...ops.linalg.complex_conjugate_transpose import complex_conjugate_transpose as call
        rng = np.random.default_rng(41)
        for dtype, tol in ((np.complex64, 3e-5), (np.complex128, 2e-12)):
            a = (rng.normal(size=(5, 9)) + 1j * rng.normal(size=(5, 9))).astype(dtype)
            h = call(a)
            self.assertEqual(h.shape, (9, 5))
            self.assertEqual(h.dtype, a.dtype)
            np.testing.assert_array_equal(call(h), a)
            b = (rng.normal(size=(5, 9)) + 1j * rng.normal(size=(5, 9))).astype(dtype)
            alpha, beta = 1.5 - 0.5j, -0.25 + 0.75j
            lhs = call(alpha * a + beta * b)
            rhs = np.conj(alpha) * call(a) + np.conj(beta) * call(b)
            np.testing.assert_allclose(lhs, rhs, rtol=tol, atol=tol)
        a = (rng.normal(size=(4, 6)) + 1j * rng.normal(size=(4, 6))).astype(np.complex128)
        x = (rng.normal(size=6) + 1j * rng.normal(size=6)).astype(np.complex128)
        y = (rng.normal(size=4) + 1j * rng.normal(size=4)).astype(np.complex128)

        def matvec(matrix, vector):
            out = np.zeros(matrix.shape[0], dtype=matrix.dtype)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    out[i] += matrix[i, j] * vector[j]
            return out

        def inner(u, v):
            total = 0j
            for i in range(u.shape[0]):
                total += np.conj(u[i]) * v[i]
            return total

        lhs = inner(matvec(a, x), y)
        rhs = inner(x, matvec(call(a), y))
        self.assertLess(abs(lhs - rhs), 1e-12)
        np.testing.assert_array_equal(call(call(a)), a)


if __name__ == '__main__':
    unittest.main()
