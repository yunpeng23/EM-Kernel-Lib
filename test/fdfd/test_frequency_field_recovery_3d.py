"""Independent reference, physics identities and contract tests for fdfd.frequency_field_recovery_3d."""
import json
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_frequency_field_recovery_3d import CASES, DTYPES, PARAMS, SMALL, make

OP = "fdfd.frequency_field_recovery_3d"
EXTRA_SHAPES = [(3, 1, 5), (5, 7, 1), (17, 19, 23)]
SEEDS = (20270130, 20270131, 20270132)


def _tol(dtype):
    return 3e-5 if np.dtype(dtype) == np.dtype("complex64") else 2e-12


def _unaligned(value):
    raw = np.empty(value.nbytes + 1, dtype=np.uint8)
    arr = np.ndarray(shape=value.shape, dtype=value.dtype, buffer=raw, offset=1)
    arr[...] = value
    return arr


def _assert_close(test, actual, expected, tol):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _runner(backend, implementation="default"):
    fn = get_operator(OP, backend, implementation)
    if backend == "numpy":
        def run(arrays, params):
            return fn(**arrays, **params)
        return run
    import cupy as cp

    def run(arrays, params):
        a = {k: cp.asarray(v) for k, v in arrays.items()}
        return cp.asnumpy(fn(**a, **params))
    return run


def _ref_curl(field, h, backward=False):
    out = np.empty(field.shape, dtype=np.complex128)
    e = field.astype(np.complex128, copy=False)
    shift = 1 if backward else -1
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        if backward:
            out[a] = (e[c] - np.roll(e[c], 1, axis=b)) / h[b] - (e[b] - np.roll(e[b], 1, axis=c)) / h[c]
        else:
            out[a] = (np.roll(e[c], shift, axis=b) - e[c]) / h[b] - (np.roll(e[b], shift, axis=c) - e[b]) / h[c]
    return out


from ...ops.fdfd.frequency_field_recovery_3d import frequency_field_recovery_3d as direct

MATERIALS = ("mu_inv",)
HAS_OMEGA = True


def cpu_reference(arrays, params):
    field = arrays["field"]
    dtype = field.dtype
    e = np.asarray(field, dtype=np.complex128)
    w = np.asarray(arrays["mu_inv"], dtype=np.float64)
    h = [float(v) for v in params["spacing"]]
    om = float(params["omega"])

    def dp(f, axis):
        m = f.shape[axis]
        ip = (np.arange(m, dtype=np.int64) + 1) % m
        return (np.take(f, ip, axis=axis) - f) / h[axis]

    c0 = dp(e[2], 1) - dp(e[1], 2)
    c1 = dp(e[0], 2) - dp(e[2], 0)
    c2 = dp(e[1], 0) - dp(e[0], 1)
    g = np.stack((c0, c1, c2), axis=0) * w[None, ...]
    out = np.empty(g.shape, dtype=np.complex128)
    out.real = -g.imag / om
    out.imag = g.real / om
    return np.ascontiguousarray(out, dtype=dtype)


def physical_checks():
    for dtype in (np.dtype("complex64"), np.dtype("complex128")):
        real = np.float32 if dtype == np.dtype("complex64") else np.float64
        tag = dtype.name
        field = np.zeros((3, 1, 2, 1), dtype=dtype)
        field[2, 0, 1, 0] = 1.0
        mu_inv = np.ones((1, 2, 1), dtype=real)
        expected = np.zeros((3, 1, 2, 1), dtype=np.complex128)
        expected[0, 0, 0, 0] = 1j
        expected[0, 0, 1, 0] = -1j
        yield Case("faraday-hand-" + tag, {"field": field, "mu_inv": mu_inv},
                   {"spacing": [1.0, 1.0, 1.0], "omega": 1.0}), expected.astype(dtype)

        shape = (4, 3, 5)
        field = np.empty((3, *shape), dtype=dtype)
        field[0] = 0.5 - 0.25j
        field[1] = -1.0 + 2.0j
        field[2] = 0.75j
        idx = np.indices(shape)
        mu_inv = (1.1 + 0.2 * np.sin(idx[0] + idx[2])).astype(real)
        expected = np.zeros((3, *shape), dtype=dtype)
        yield Case("constant-field-" + tag, {"field": field, "mu_inv": mu_inv},
                   {"spacing": [0.7, 1.1, 0.9], "omega": 1.3}), expected

        shape = (4, 3, 32)
        theta = 2.0 * np.pi / 32.0
        k = np.arange(32, dtype=np.float64)
        field = np.zeros((3, *shape), dtype=np.complex128)
        field[0] = np.exp(-1j * theta * k)[None, None, :]
        mu_inv = np.full(shape, 0.75, dtype=real)
        field_out = field.astype(dtype)
        omega = 1.2
        factor = 1j / omega * 0.75 * (np.exp(-1j * theta) - 1.0) / 0.9
        expected = np.zeros((3, *shape), dtype=np.complex128)
        expected[1] = factor * field_out.astype(np.complex128)[0]
        yield Case("plane-wave-z-" + tag, {"field": field_out, "mu_inv": mu_inv},
                   {"spacing": [0.7, 1.1, 0.9], "omega": omega}), expected.astype(dtype)

        shape = (6, 4, 5)
        field = np.zeros((3, *shape), dtype=np.complex128)
        xs = np.arange(shape[0], dtype=np.float64)[:, None, None]
        field[1] = np.exp(1j * 2.0 * np.pi * xs / shape[0])
        mu_inv = (1.2 + 0.1 * np.cos(np.indices(shape)[0])).astype(real)
        field_out = field.astype(dtype)
        ey = field_out.astype(np.complex128)[1]
        dx_plus_ey = (np.take(ey, (np.arange(shape[0]) + 1) % shape[0], axis=0) - ey) / 0.7
        expected = np.zeros((3, *shape), dtype=np.complex128)
        expected[2] = (1j / 1.3) * mu_inv.astype(np.float64) * dx_plus_ey
        yield Case("weighted-mode-" + tag, {"field": field_out, "mu_inv": mu_inv},
                   {"spacing": [0.7, 1.1, 0.9], "omega": 1.3}), expected.astype(dtype)


def _check_identities(test, backend):
    run = _runner(backend)
    for dtype, tol in (("complex64", 3e-5), ("complex128", 2e-12)):
        case = make((7, 8, 9), dtype, 4242, dict(PARAMS))
        arrays, params = case.arrays, case.params
        h = [float(v) for v in params["spacing"]]
        om = float(params["omega"])
        out = run(arrays, params)
        ce = _ref_curl(arrays["field"], h, backward=False)
        mu = 1.0 / arrays["mu_inv"].astype(np.float64)
        np.testing.assert_allclose(ce, -1j * om * mu[None] * out, rtol=tol, atol=tol)
        np.testing.assert_allclose(out, cpu_reference(arrays, params), rtol=tol, atol=tol)

        rng = np.random.default_rng(99)
        shape = arrays["field"].shape
        e1 = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.dtype(dtype))
        e2 = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.dtype(dtype))
        mixed = {**arrays, "field": (0.5 * e1 - 0.25j * e2).astype(np.dtype(dtype))}
        lhs = run(mixed, params)
        rhs = 0.5 * run({**arrays, "field": e1}, params) - 0.25j * run({**arrays, "field": e2}, params)
        np.testing.assert_allclose(lhs, rhs, rtol=tol, atol=tol)

        scaled_p = dict(params, omega=float(params["omega"]) * 2.0)
        np.testing.assert_allclose(run(arrays, scaled_p), 0.5 * out, rtol=tol, atol=tol)

    shape = (4, 5, 64)
    theta = 2.0 * np.pi / 64.0
    z = np.arange(64, dtype=np.float64)[None, None, :] * theta
    e = np.zeros((3, *shape), dtype=np.complex128)
    e[0] = np.broadcast_to(np.exp(-1j * z), (4, 5, 64))
    arr = {"field": e, "mu_inv": np.ones(shape, dtype=np.float64)}
    out = run(arr, {"spacing": [1.0, 1.0, 1.0], "omega": 1.0})
    poynting_ex_hy = np.sum(np.conj(e[0]) * out[1]).real
    test.assertGreater(float(poynting_ex_hy), 0.0)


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

    def test_case_builder(self):
        self.assertEqual(len(CASES), 3)
        self.assertEqual(len(SMALL), 3)
        self.assertEqual(tuple(DTYPES), ("complex64", "complex128"))
        json.dumps(PARAMS)
        for dtype in DTYPES:
            for shape in SMALL:
                case = make(shape, dtype, 123, None)
                self.assertIsInstance(case, Case)
                self.assertEqual(case.arrays["field"].shape, (3, *shape))
                self.assertEqual(case.arrays["field"].dtype, np.dtype(dtype))
                real = np.float32 if dtype == "complex64" else np.float64
                for key in MATERIALS:
                    arr = case.arrays[key]
                    self.assertEqual(arr.shape, tuple(shape))
                    self.assertEqual(arr.dtype, np.dtype(real))
                    self.assertTrue(arr.flags.c_contiguous)
                self.assertTrue(np.min(case.arrays["mu_inv"]) > 0)
                if "epsilon" in case.arrays:
                    self.assertTrue(np.min(case.arrays["epsilon"]) > 0)
                if "sigma" in case.arrays:
                    self.assertTrue(np.min(case.arrays["sigma"]) >= 0)
                self.assertEqual(list(case.params["spacing"]), list(PARAMS["spacing"]))
        custom = make(SMALL[1], "complex64", 7, {"spacing": [0.8, 0.9, 1.3]})
        self.assertEqual(list(custom.params["spacing"]), [0.8, 0.9, 1.3])
        if HAS_OMEGA:
            self.assertAlmostEqual(float(custom.params["omega"]), float(PARAMS["omega"]))

    def test_physical_checks_numpy(self):
        default_fn = get_operator(OP, "numpy")
        explicit_fn = get_operator(OP, "numpy", "numpy_roll")
        direct_fn = direct
        count = 0
        for case, expected in physical_checks():
            with self.subTest(case=case.name):
                tol = _tol(expected.dtype)
                before = {k: v.tobytes() for k, v in case.arrays.items()}
                for fn in (default_fn, explicit_fn, direct_fn):
                    out = fn(**case.arrays, **case.params)
                    _assert_close(self, out, expected, tol)
                for k, v in case.arrays.items():
                    self.assertEqual(v.tobytes(), before[k])
                count += 1
        self.assertGreaterEqual(count, 4)

    def test_reference_and_shapes_numpy(self):
        f = get_operator(OP, "numpy")
        shapes = list(SMALL) + EXTRA_SHAPES + list(CASES)
        for dtype in DTYPES:
            tol = _tol(dtype)
            for shape in shapes:
                with self.subTest(shape=shape, dtype=dtype):
                    case = make(shape, dtype, 20261216, dict(PARAMS))
                    before = {k: v.tobytes() for k, v in case.arrays.items()}
                    expected = cpu_reference(case.arrays, case.params)
                    self.assertEqual(expected.shape, (3, *shape))
                    self.assertEqual(expected.dtype, np.dtype(dtype))
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, expected, tol)
                    self.assertTrue(out.flags.c_contiguous)
                    for k, v in case.arrays.items():
                        self.assertEqual(v.tobytes(), before[k])
                        self.assertFalse(np.shares_memory(out, v))

    def test_physical_and_identities_cuda(self):
        if os.getenv("EM_KERNEL_TEST_CUDA") != "1":
            self.skipTest("requires NVIDIA")
        import cupy as cp
        run_default = _runner("cuda")
        run_explicit = _runner("cuda", "cuda_b256")
        for case, expected in physical_checks():
            for fn in (run_default, run_explicit):
                out = fn(case.arrays, case.params)
                _assert_close(self, out, expected, _tol(expected.dtype))
        _check_identities(self, "cuda")
        stream = cp.cuda.Stream(non_blocking=True)
        f = get_operator(OP, "cuda")
        f_explicit = get_operator(OP, "cuda", "cuda_b256")
        for dtype in DTYPES:
            tol = _tol(dtype)
            for index, shape in enumerate(SMALL):
                case = make(shape, dtype, 900 + index, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    out1 = f(**arrays, **case.params)
                    out2 = f_explicit(**arrays, **case.params)
                stream.synchronize()
                for out in (out1, out2):
                    host = cp.asnumpy(out)
                    _assert_close(self, host, expected, tol)
                    self.assertFalse(any(cp.may_share_memory(out, v) for v in arrays.values()))
                for k in arrays:
                    np.testing.assert_array_equal(cp.asnumpy(arrays[k]), case.arrays[k])

    def test_identities_numpy(self):
        _check_identities(self, "numpy")

    def test_contract_numpy(self):
        _run_contract(self, get_operator(OP, "numpy"), "numpy")

    @unittest.skipUnless(os.getenv("EM_KERNEL_TEST_CUDA") == "1", "requires NVIDIA")
    def test_contract_cuda(self):
        import cupy as cp
        f = get_operator(OP, "cuda")
        _run_contract(self, f, "cuda")
        case = make(SMALL[1], "complex64", 31, dict(PARAMS))
        host_arrays = case.arrays
        params = case.params
        device = {k: cp.asarray(v) for k, v in host_arrays.items()}
        with self.assertRaises((TypeError, ValueError)):
            f(**host_arrays, **params, backend="cuda")
        with self.assertRaises(ValueError):
            f(**device, **params, implementation="numpy_roll")


def _run_contract(test, f, backend):
    if backend == "numpy":
        xp = np
    else:
        import cupy as xp
    for dtype in DTYPES:
        case = make((4, 3, 5), dtype, 55, dict(PARAMS))
        host = case.arrays
        arrays = host if backend == "numpy" else {k: xp.asarray(v) for k, v in host.items()}
        params = dict(case.params)
        out = f(**arrays, **params)
        test.assertFalse(any(xp.may_share_memory(out, v) for v in arrays.values()))
        other_real = np.float64 if np.dtype(dtype) == np.complex64 else np.float32
        for mat in MATERIALS:
            v = arrays[mat]
            bad_list = [
                v.astype(np.complex64 if np.dtype(dtype) == np.complex64 else np.complex128),
                v.astype(other_real),
                v.astype(np.int32),
                v[::-1],
                v[..., :1],
                v[None, ...],
                v.reshape(-1),
                xp.broadcast_to(v, (3, *v.shape)),
            ]
            if backend == "numpy":
                bad_list.append(_unaligned(v))
            for bad in bad_list:
                with test.subTest(key=mat, shape=getattr(bad, "shape", None), dtype=getattr(bad, "dtype", None)):
                    with test.assertRaises((TypeError, ValueError)):
                        f(**{**arrays, mat: bad}, **params)
            for bad_scalar in (1.0, [1.0], None):
                with test.assertRaises((TypeError, ValueError)):
                    f(**{**arrays, mat: bad_scalar}, **params)
        fv = arrays["field"]
        bad_fields = [
            fv.real.astype(np.float32 if dtype == "complex64" else np.float64),
            fv.astype(np.complex128 if dtype == "complex64" else np.complex64),
            fv[0],
            fv[:2],
            fv[None, ...],
            fv[..., ::-1],
            fv[..., :0],
        ]
        if backend == "numpy":
            bad_fields.append(_unaligned(fv))
        for bad in bad_fields:
            with test.assertRaises((TypeError, ValueError)):
                f(**{**arrays, "field": bad}, **params)
        bad_spacings = [
            [0.7, 1.1], [0.7, 1.1, 0.9, 1.0], 0.7, None, "0.7",
            [[0.7, 1.1, 0.9]], [0.0, 1.1, 0.9], [-0.7, 1.1, 0.9],
            [np.nan, 1.1, 0.9], [np.inf, 1.1, 0.9], [True, 1.1, 0.9],
            [0.7 + 0j, 1.1, 0.9],
        ]
        if dtype == "complex64":
            bad_spacings.extend([[1e300, 1.1, 0.9], [1e-99, 1.1, 0.9]])
        for sp in bad_spacings:
            with test.subTest(spacing=sp):
                with test.assertRaises((TypeError, ValueError)):
                    f(**arrays, **{**params, "spacing": sp})
        if HAS_OMEGA:
            bad_omegas = [0, -1.0, np.nan, np.inf, -np.inf, True, np.bool_(True),
                          1 + 2j, "0.8", [0.8], None]
            if dtype == "complex64":
                bad_omegas.extend([1e-99, 1e300])
            for om in bad_omegas:
                with test.subTest(omega=om):
                    with test.assertRaises((TypeError, ValueError)):
                        f(**arrays, **{**params, "omega": om})
        with test.assertRaises(ValueError):
            f(**arrays, **params, backend="not-a-backend")
        with test.assertRaises(ValueError):
            f(**arrays, **params, implementation="not-an-implementation")
    with test.assertRaises(ValueError):
        get_operator(OP, backend, "not-an-implementation")
    f_numpy = get_operator(OP, "numpy")
    case = make(SMALL[1], "complex64", 61, dict(PARAMS))
    with test.assertRaises(ValueError):
        f_numpy(**case.arrays, **case.params, implementation="cuda_b256")
    valid_sp = np.array(PARAMS["spacing"], dtype=np.float64)
    ref_case = make(SMALL[1], "complex64", 62, dict(PARAMS))
    p_a = dict(ref_case.params, spacing=tuple(PARAMS["spacing"]))
    p_b = dict(ref_case.params, spacing=valid_sp)
    out_a = f_numpy(**ref_case.arrays, **p_a)
    out_b = f_numpy(**ref_case.arrays, **p_b)
    np.testing.assert_allclose(out_a, out_b, rtol=0, atol=0)


class RealShapes(unittest.TestCase):
    @unittest.skipUnless(os.getenv("EM_KERNEL_TEST_CUDA") == "1", "requires NVIDIA")
    def test_large_single(self):
        import cupy as cp
        f = get_operator(OP, "cuda")
        for i, shape in enumerate(CASES):
            case = make(shape, "complex64", SEEDS[i], dict(PARAMS))
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            _assert_close(self, got, cpu_reference(case.arrays, case.params), 3e-5)

    @unittest.skipUnless(os.getenv("EM_KERNEL_TEST_CUDA") == "1", "requires NVIDIA")
    def test_large_double(self):
        import cupy as cp
        f = get_operator(OP, "cuda")
        for i, shape in enumerate(CASES):
            case = make(shape, "complex128", SEEDS[i] + 100, dict(PARAMS))
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            _assert_close(self, got, cpu_reference(case.arrays, case.params), 2e-12)


if __name__ == "__main__":
    unittest.main()
