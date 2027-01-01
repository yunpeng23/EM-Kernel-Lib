"""Independent CPU reference, physics checks and API tests for linalg.diagonal_preconditioner."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_diagonal_preconditioner import CASES, DTYPES, PARAMS, SMALL, make

OP = "linalg.diagonal_preconditioner"


def _tol(dtype):
    return 3e-5 if np.dtype(dtype) == np.complex64 else 2e-12


def cpu_reference(arrays, params):
    x = arrays["x"]
    diagonal = arrays["diagonal"]
    dtype = x.dtype
    high = x.astype(np.complex128) / diagonal.astype(np.complex128)
    return high.astype(dtype)


def physical_checks():
    yield Case(
        "diag-ratio-example",
        {"diagonal": np.array([1 + 1j, 2 + 0j], dtype=np.complex128),
         "x": np.array([1 + 1j, 3j], dtype=np.complex128)},
        {}), np.array([1 + 0j, 1.5j], dtype=np.complex128)
    yield Case(
        "diag-imaginary-unit",
        {"diagonal": np.array([1j], dtype=np.complex128),
         "x": np.array([1 + 0j], dtype=np.complex128)},
        {}), np.array([-1j], dtype=np.complex128)
    yield Case(
        "diag-cancel-phase",
        {"diagonal": np.array([1 + 1j], dtype=np.complex128),
         "x": np.array([1 - 1j], dtype=np.complex128)},
        {}), np.array([-1j], dtype=np.complex128)
    yield Case(
        "diag-identity",
        {"diagonal": np.ones(5, dtype=np.complex128),
         "x": np.array([1 + 2j, -3j, 4, -5 - 6j, 7j], dtype=np.complex128)},
        {}), np.array([1 + 2j, -3j, 4, -5 - 6j, 7j], dtype=np.complex128)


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
        case = make(SMALL[1], "complex64", 14, {})
        arrays = case.arrays
        diagonal, x = arrays["diagonal"], arrays["x"]
        out = f(**arrays)
        self.assertFalse(np.shares_memory(out, diagonal))
        self.assertFalse(np.shares_memory(out, x))
        bad_diagonal = [diagonal.real.copy(), diagonal.astype(np.complex128),
                        diagonal.reshape(1, -1), diagonal[::-1],
                        np.empty(0, dtype=diagonal.dtype)]
        raw_d = np.empty(diagonal.nbytes + 1, dtype=np.uint8)
        bad_diagonal.append(raw_d[1:].view(diagonal.dtype))
        for bad in bad_diagonal:
            with self.assertRaises((TypeError, ValueError)):
                f(diagonal=bad, x=x)
        raw_x = np.empty(x.nbytes + 1, dtype=np.uint8)
        bad_x = [x.real.copy(), x.astype(np.complex128), x[::-1],
                 np.empty(0, dtype=x.dtype), raw_x[1:].view(x.dtype)]
        for bad in bad_x:
            with self.assertRaises((TypeError, ValueError)):
                f(diagonal=diagonal, x=bad)
        with self.assertRaises((TypeError, ValueError)):
            f(diagonal=diagonal, x=x[:-1])
        with self.assertRaises((TypeError, ValueError)):
            f(diagonal=diagonal[:-1], x=x)
        with self.assertRaises(ValueError):
            f(**arrays, backend="cpu")
        with self.assertRaises(ValueError):
            f(**arrays, implementation="missing")
        with self.assertRaises(ValueError):
            f(**arrays, implementation="cuda_b256")
        with self.assertRaises(ValueError):
            get_operator(OP, "numpy", "missing")

    def test_identities(self):
        from ...ops.linalg.diagonal_preconditioner import diagonal_preconditioner as call
        one = np.ones(7, dtype=np.complex128)
        x = (np.arange(7) + 1j * (np.arange(7) - 3)).astype(np.complex128)
        np.testing.assert_array_equal(call(one, x), x)
        const = 2.0 - 3.0j
        np.testing.assert_allclose(
            call(np.full(7, const, dtype=np.complex128), x), x / const,
            rtol=2e-12, atol=2e-12)
        rng = np.random.default_rng(51)
        for dtype, tol in ((np.complex64, 3e-5), (np.complex128, 2e-12)):
            diagonal = (rng.uniform(0.5, 1.5, size=29) *
                        np.exp(1j * rng.uniform(0, 2 * np.pi, size=29))).astype(dtype)
            vector = (rng.normal(size=29) + 1j * rng.normal(size=29)).astype(dtype)
            result = call(diagonal, vector)
            self.assertEqual(result.dtype, dtype)
            np.testing.assert_allclose(result * diagonal, vector, rtol=tol * 10, atol=tol * 10)
            scaled = call(diagonal * dtype(2.0), vector)
            np.testing.assert_allclose(
                scaled, result / np.asarray(2.0, dtype=dtype), rtol=tol, atol=tol)
        unit = np.array([1 + 0j], dtype=np.complex128)
        np.testing.assert_array_equal(
            call(np.array([1j], dtype=np.complex128), unit),
            np.array([-1j], dtype=np.complex128))
        np.testing.assert_allclose(
            call(np.array([1 + 1j]), np.array([1 - 1j])),
            np.array([-1j]), rtol=2e-12, atol=2e-12)


if __name__ == '__main__':
    unittest.main()
