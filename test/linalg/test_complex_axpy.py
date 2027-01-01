"""Independent CPU reference, physics checks and API tests for linalg.complex_axpy."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_complex_axpy import CASES, DTYPES, PARAMS, SMALL, make

OP = "linalg.complex_axpy"


def _tol(dtype):
    return 3e-5 if np.dtype(dtype) == np.complex64 else 2e-12


def cpu_reference(arrays, params):
    x = arrays["x"]
    y = arrays["y"]
    dtype = x.dtype
    alpha = complex(params["alpha"])
    high = alpha * x.astype(np.complex128) + y.astype(np.complex128)
    return high.astype(dtype)


def _physical(name, alpha, x, y, expected):
    arrays = {
        "x": np.ascontiguousarray(x, dtype=np.complex128),
        "y": np.ascontiguousarray(y, dtype=np.complex128),
    }
    case = Case(name, arrays, {"alpha": complex(alpha)})
    return case, np.ascontiguousarray(expected, dtype=np.complex128)


def physical_checks():
    yield _physical(
        "axpy-complex-alpha", 1 + 2j,
        [1, 1j], [-1, 0],
        [2j, -2 + 1j])
    yield _physical(
        "axpy-zero-alpha", 0,
        [1 + 2j, -3j, 4], [2 - 1j, 5, -1 + 2j],
        [2 - 1j, 5, -1 + 2j])
    yield _physical(
        "axpy-imaginary-alpha", 1j,
        [1, 1j, -2], [0, 1, -3j],
        [1j, 0, -5j])
    yield _physical(
        "axpy-identity-alpha", 1,
        [1 - 2j, 3j], [4, -1 + 1j],
        [5 - 2j, -1 + 4j])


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
        case = make(SMALL[1], "complex64", 14, dict(PARAMS))
        arrays, params = case.arrays, case.params
        x, y = arrays["x"], arrays["y"]
        out = f(**arrays, **params)
        self.assertFalse(np.shares_memory(out, x))
        self.assertFalse(np.shares_memory(out, y))
        bad_x = [x.astype(np.float32), x.astype(np.float64), x.astype(np.complex128),
                 x.reshape(1, -1), x[::-1], np.empty(0, dtype=x.dtype)]
        raw = np.empty(x.nbytes + 1, dtype=np.uint8)
        bad_x.append(raw[1:].view(x.dtype))
        for bad in bad_x:
            with self.assertRaises((TypeError, ValueError)):
                f(**{**arrays, "x": bad}, **params)
        with self.assertRaises((TypeError, ValueError)):
            f(x=x, y=y.astype(np.complex128), **params)
        with self.assertRaises((TypeError, ValueError)):
            f(x=x, y=y[:-1], **params)
        for bad_alpha in (True, np.bool_(True), np.nan, np.inf, complex(np.inf, 1.0),
                          np.nan + 1j, [1.0, 2.0], np.array(1.0 + 2.0j), "1", None):
            with self.assertRaises((TypeError, ValueError)):
                f(alpha=bad_alpha, x=x, y=y)
        with self.assertRaises(ValueError):
            f(**arrays, **params, backend="cpu")
        with self.assertRaises(ValueError):
            f(**arrays, **params, implementation="missing")
        with self.assertRaises(ValueError):
            f(**arrays, **params, implementation="cuda_b256")
        with self.assertRaises(ValueError):
            get_operator(OP, "numpy", "missing")

    def test_identities(self):
        from ...ops.linalg.complex_axpy import complex_axpy as call
        x = np.array([1.0 + 0.0j, 0.0 + 1.0j], dtype=np.complex128)
        y = np.array([-1.0 + 0.0j, 0.0 + 0.0j], dtype=np.complex128)
        np.testing.assert_allclose(call(1 + 2j, x, y), np.array([2j, -2 + 1j]))
        np.testing.assert_array_equal(call(0, x, y), y)
        np.testing.assert_allclose(call(1, x, y), x + y)
        np.testing.assert_allclose(call(-1, x, y), y - x)
        np.testing.assert_allclose(call(1j, x, y), 1j * x + y)
        rng = np.random.default_rng(31)
        for dtype, tol in ((np.complex64, 3e-5), (np.complex128, 2e-12)):
            a = (rng.normal(size=33) + 1j * rng.normal(size=33)).astype(dtype)
            b = (rng.normal(size=33) + 1j * rng.normal(size=33)).astype(dtype)
            c = (rng.normal(size=33) + 1j * rng.normal(size=33)).astype(dtype)
            alpha = 1.25 - 0.5j
            lhs = call(alpha, a + b, c)
            rhs = call(alpha, a, c) + alpha * b
            np.testing.assert_allclose(lhs, rhs, rtol=tol, atol=tol)
        single = np.array([1 + 1j], dtype=np.complex64)
        np.testing.assert_array_equal(
            call(np.complex64(2 + 0j), single, single), single * np.complex64(3))


if __name__ == '__main__':
    unittest.main()
