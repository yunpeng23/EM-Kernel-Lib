"""Independent reference, physics identities and contract tests for fdfd.maxwell_curl_curl_3d."""
import json
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_maxwell_curl_curl_3d import CASES, DTYPES, PARAMS, SMALL, make

OP = "fdfd.maxwell_curl_curl_3d"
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


from ...ops.fdfd.maxwell_curl_curl_3d import maxwell_curl_curl_3d as direct

MATERIALS = ("mu_inv",)
HAS_OMEGA = False


def _dm(f, axis, h):
    m = f.shape[axis]
    im = (np.arange(m, dtype=np.int64) - 1) % m
    return (f - np.take(f, im, axis=axis)) / h[axis]


def _dp(f, axis, h):
    m = f.shape[axis]
    ip = (np.arange(m, dtype=np.int64) + 1) % m
    return (np.take(f, ip, axis=axis) - f) / h[axis]


def cpu_reference(arrays, params):
    field = arrays["field"]
    dtype = field.dtype
    e = np.asarray(field, dtype=np.complex128)
    w = np.asarray(arrays["mu_inv"], dtype=np.float64)
    h = [float(v) for v in params["spacing"]]
    c0 = _dp(e[2], 1, h) - _dp(e[1], 2, h)
    c1 = _dp(e[0], 2, h) - _dp(e[2], 0, h)
    c2 = _dp(e[1], 0, h) - _dp(e[0], 1, h)
    g = np.stack((c0, c1, c2), axis=0) * w[None, ...]
    k0 = _dm(g[2], 1, h) - _dm(g[1], 2, h)
    k1 = _dm(g[0], 2, h) - _dm(g[2], 0, h)
    k2 = _dm(g[1], 0, h) - _dm(g[0], 1, h)
    out = np.stack((k0, k1, k2), axis=0)
    return np.ascontiguousarray(out, dtype=dtype)


def physical_checks():
    for dtype in (np.dtype("complex64"), np.dtype("complex128")):
        real = np.float32 if dtype == np.dtype("complex64") else np.float64
        tag = dtype.name
        field = np.zeros((3, 1, 2, 1), dtype=dtype)
        field[2, 0, 1, 0] = 1.0
        mu_inv = np.ones((1, 2, 1), dtype=real)
        expected = np.zeros((3, 1, 2, 1), dtype=np.complex128)
        expected[2, 0, 0, 0] = -2.0
        expected[2, 0, 1, 0] = 2.0
        yield Case("curl-curl-hand-" + tag, {"field": field, "mu_inv": mu_inv},
                   {"spacing": [1.0, 1.0, 1.0]}), expected.astype(dtype)

        shape = (4, 3, 5)
        field = np.empty((3, *shape), dtype=dtype)
        field[0] = 1.0 - 0.5j
        field[1] = -2.0j
        field[2] = 0.3 + 0.4j
        idx = np.indices(shape)
        mu_inv = (1.0 + 0.3 * np.sin(idx[1] + 2 * idx[2])).astype(real)
        expected = np.zeros((3, *shape), dtype=dtype)
        yield Case("constant-curl-null-" + tag, {"field": field, "mu_inv": mu_inv},
                   {"spacing": [0.8, 1.1, 0.9]}), expected

        shape = (5, 6, 4)
        rng = np.random.default_rng(707)
        field = (rng.standard_normal((3, *shape)) + 1j * rng.standard_normal((3, *shape))).astype(dtype)
        mu_inv = (0.6 + rng.random(shape)).astype(real)
        arrays = {"field": field, "mu_inv": mu_inv}
        params = {"spacing": [0.7, 1.1, 0.9]}
        yield Case("nonuniform-weight-" + tag, arrays, params), cpu_reference(arrays, params)


def _check_identities(test, backend):
    run = _runner(backend)
    for dtype, tol in (("complex64", 3e-5), ("complex128", 2e-12)):
        case = make((7, 6, 5), dtype, 818, dict(PARAMS))
        arrays, params = case.arrays, case.params
        h = [float(v) for v in params["spacing"]]
        out = run(arrays, params)
        ref_cc = _ref_curl(arrays["mu_inv"][None] * _ref_curl(arrays["field"], h, False), h, True)
        np.testing.assert_allclose(out, ref_cc, rtol=tol, atol=tol)

        phi = (np.random.default_rng(12).standard_normal(tuple(arrays["field"].shape[1:]))
               + 1j * np.random.default_rng(13).standard_normal(tuple(arrays["field"].shape[1:]))).astype(np.dtype(dtype))
        grad = np.empty((3, *phi.shape), dtype=np.dtype(dtype))
        for a in range(3):
            grad[a] = (np.roll(phi, -1, axis=a) - phi) / h[a]
        ke_grad = run({"field": np.ascontiguousarray(grad), "mu_inv": arrays["mu_inv"]}, params)
        bound = 5e-4 if dtype == "complex64" else 1e-11
        test.assertLess(float(np.max(np.abs(ke_grad))), bound)

        scaled_mu = {**arrays, "mu_inv": (arrays["mu_inv"] * np.array(2.5, dtype=arrays["mu_inv"].dtype)).astype(arrays["mu_inv"].dtype)}
        np.testing.assert_allclose(run(scaled_mu, params), 2.5 * out, rtol=tol, atol=tol)

    shape = (6, 5, 7)
    rng = np.random.default_rng(313)
    mu = (0.5 + rng.random(shape)).astype(np.float64)
    e_arr = (rng.standard_normal((3, *shape)) + 1j * rng.standard_normal((3, *shape))).astype(np.complex128)
    f_arr = (rng.standard_normal((3, *shape)) + 1j * rng.standard_normal((3, *shape))).astype(np.complex128)
    params = {"spacing": [0.7, 1.1, 0.9]}
    ke = run({"field": e_arr, "mu_inv": mu}, params)
    kf = run({"field": f_arr, "mu_inv": mu}, params)
    ip_kf_e = np.sum(np.conj(ke) * f_arr)
    ip_f_ke = np.sum(np.conj(e_arr) * kf)
    test.assertLess(abs(ip_kf_e - ip_f_ke), 1e-9)
    quad = np.sum(np.conj(e_arr) * ke)
    test.assertLess(abs(quad.imag), 1e-9)
    test.assertGreaterEqual(quad.real, -1e-9)
    expected_quad = np.sum(np.conj(mu * _ref_curl(e_arr, params["spacing"], False)) * _ref_curl(e_arr, params["spacing"], False))
    test.assertGreaterEqual(expected_quad.real, 0.0)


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
