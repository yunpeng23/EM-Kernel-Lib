"""Independent reference, physics identities and contract tests for fdfd.maxwell_operator_3d."""
import json
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_maxwell_operator_3d import CASES, DTYPES, PARAMS, SMALL, make

OP = "fdfd.maxwell_operator_3d"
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


from ...ops.fdfd.maxwell_operator_3d import maxwell_operator_3d as direct

MATERIALS = ("epsilon", "sigma", "mu_inv")
HAS_OMEGA = True


def _dp(f, axis, h):
    m = f.shape[axis]
    ip = (np.arange(m, dtype=np.int64) + 1) % m
    return (np.take(f, ip, axis=axis) - f) / h[axis]


def _dm(f, axis, h):
    m = f.shape[axis]
    im = (np.arange(m, dtype=np.int64) - 1) % m
    return (f - np.take(f, im, axis=axis)) / h[axis]


def cpu_reference(arrays, params):
    field = arrays["field"]
    dtype = field.dtype
    e = np.asarray(field, dtype=np.complex128)
    eps = np.asarray(arrays["epsilon"], dtype=np.float64)
    sig = np.asarray(arrays["sigma"], dtype=np.float64)
    w = np.asarray(arrays["mu_inv"], dtype=np.float64)
    h = [float(v) for v in params["spacing"]]
    om = float(params["omega"])
    c0 = _dp(e[2], 1, h) - _dp(e[1], 2, h)
    c1 = _dp(e[0], 2, h) - _dp(e[2], 0, h)
    c2 = _dp(e[1], 0, h) - _dp(e[0], 1, h)
    g = np.stack((c0, c1, c2), axis=0) * w[None, ...]
    k0 = _dm(g[2], 1, h) - _dm(g[1], 2, h)
    k1 = _dm(g[0], 2, h) - _dm(g[2], 0, h)
    k2 = _dm(g[1], 0, h) - _dm(g[0], 1, h)
    k = np.stack((k0, k1, k2), axis=0)
    mr = -(om * om) * eps
    mi = om * sig
    out = np.empty_like(k)
    out.real = k.real + mr[None] * e.real - mi[None] * e.imag
    out.imag = k.imag + mr[None] * e.imag + mi[None] * e.real
    return np.ascontiguousarray(out, dtype=dtype)


def physical_checks():
    for dtype in (np.dtype("complex64"), np.dtype("complex128")):
        real = np.float32 if dtype == np.dtype("complex64") else np.float64
        tag = dtype.name
        shape = (3, 2, 4)
        mu_inv = np.ones(shape, dtype=real)
        eps = np.full(shape, 2.0, dtype=real)
        sig = np.full(shape, 0.5, dtype=real)
        for comp, val, expect in ((0, 1.0 + 0j, -2.0 + 0.5j), (1, 1j, -0.5 - 2.0j)):
            field = np.zeros((3, *shape), dtype=dtype)
            field[comp] = val
            expected = np.zeros((3, *shape), dtype=np.complex128)
            expected[comp] = expect
            yield Case("maxwell-mass-const-" + str(comp) + "-" + tag,
                       {"field": field, "epsilon": eps.copy(), "sigma": sig.copy(), "mu_inv": mu_inv.copy()},
                       {"spacing": [0.7, 1.1, 0.9], "omega": 1.0}), expected.astype(dtype)

        field = np.zeros((3, *shape), dtype=dtype)
        field[0] = 1.2 - 0.7j
        field[2] = -0.3 + 0.9j
        params = {"spacing": [0.8, 1.0, 1.2], "omega": 1.4}
        e_c = field.astype(np.complex128)
        expected = (-params["omega"] ** 2 * 2.0 + 1j * params["omega"] * 0.5) * e_c
        yield Case("maxwell-loss-phase-" + tag,
                   {"field": field, "epsilon": eps.copy(), "sigma": sig.copy(), "mu_inv": mu_inv.copy()},
                   params), expected.astype(dtype)

        nx, ny, nz = 5, 3, 16
        m = 2
        z = np.arange(nz, dtype=np.float64)[None, None, :]
        field = np.zeros((3, nx, ny, nz), dtype=np.complex128)
        field[0] = np.exp(-1j * 2.0 * np.pi * m * z / nz)
        mu_arr = np.full((nx, ny, nz), 0.8, dtype=real)
        e_arr = np.full((nx, ny, nz), 2.0, dtype=real)
        s_arr = np.full((nx, ny, nz), 0.3, dtype=real)
        field_out = field.astype(dtype)
        ez = field_out.astype(np.complex128)[0]
        hz = 0.9
        c_plus = (np.roll(ez, -1, axis=-1) - ez) / hz
        kx = -0.8 * (c_plus - np.roll(c_plus, 1, axis=-1)) / hz
        om = 1.1
        mass = (-om * om * 2.0 + 1j * om * 0.3) * ez
        expected = np.zeros((3, nx, ny, nz), dtype=np.complex128)
        expected[0] = kx + mass
        yield Case("maxwell-1d-helholtz-" + tag,
                   {"field": field_out, "epsilon": e_arr, "sigma": s_arr, "mu_inv": mu_arr},
                   {"spacing": [0.7, 1.1, 0.9], "omega": om}), expected.astype(dtype)


def _check_identities(test, backend):
    run = _runner(backend)
    for dtype, tol in (("complex64", 3e-5), ("complex128", 2e-12)):
        case = make((7, 5, 6), dtype, 919, dict(PARAMS))
        arrays, params = case.arrays, case.params
        h = [float(v) for v in params["spacing"]]
        om = float(params["omega"])
        out = run(arrays, params)
        k_ref = _ref_curl(arrays["mu_inv"][None] * _ref_curl(arrays["field"], h, False), h, True)
        e = arrays["field"].astype(np.complex128)
        mass = (-om * om * arrays["epsilon"] + 1j * om * arrays["sigma"])[None] * e
        np.testing.assert_allclose(out, k_ref + mass, rtol=tol, atol=tol)
        np.testing.assert_allclose(out, cpu_reference(arrays, params), rtol=tol, atol=tol)

        phi = (np.random.default_rng(41).standard_normal(tuple(e.shape[1:]))
               + 1j * np.random.default_rng(42).standard_normal(tuple(e.shape[1:]))).astype(np.dtype(dtype))
        grad = np.empty_like(arrays["field"])
        for a in range(3):
            grad[a] = ((np.roll(phi, -1, axis=a) - phi) / h[a]).astype(np.dtype(dtype))
        g_out = run({**arrays, "field": np.ascontiguousarray(grad)}, params)
        atol = 3e-3 if dtype == "complex64" else 1e-11
        m_grad = (-om * om * arrays["epsilon"] + 1j * om * arrays["sigma"])[None] * grad.astype(np.complex128)
        np.testing.assert_allclose(g_out, m_grad, rtol=tol, atol=atol)

    shape = (6, 5, 4)
    rng = np.random.default_rng(515)
    mu = (0.5 + rng.random(shape)).astype(np.float64)
    eps = (1.0 + rng.random(shape)).astype(np.float64)
    sig0 = np.zeros(shape, dtype=np.float64)
    sig = (0.1 + 0.4 * rng.random(shape)).astype(np.float64)
    e_arr = (rng.standard_normal((3, *shape)) + 1j * rng.standard_normal((3, *shape))).astype(np.complex128)
    f_arr = (rng.standard_normal((3, *shape)) + 1j * rng.standard_normal((3, *shape))).astype(np.complex128)
    params = {"spacing": [0.7, 1.1, 0.9], "omega": 1.25}
    om = params["omega"]

    fn = get_operator(OP, backend)
    if backend == "numpy":
        def call128(**kw):
            return fn(**kw)
    else:
        import cupy as cp

        def call128(**kw):
            a = {k: (cp.asarray(v) if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
            return cp.asnumpy(fn(**a))

    lossless = dict(field=e_arr, epsilon=eps, sigma=sig0, mu_inv=mu)
    ke = call128(**lossless, **params)
    kf = call128(field=f_arr, epsilon=eps, sigma=sig0, mu_inv=mu, **params)
    test.assertLess(abs(np.sum(np.conj(ke) * f_arr) - np.sum(np.conj(e_arr) * kf)), 1e-9)

    ae = call128(field=e_arr, epsilon=eps, sigma=sig, mu_inv=mu, **params)
    quad = np.sum(np.conj(e_arr) * ae)
    expected_imag = om * float(np.sum(sig * (e_arr.real ** 2 + e_arr.imag ** 2)))
    test.assertLess(abs(quad.imag - expected_imag), 1e-9 * max(1.0, abs(expected_imag)))
    test.assertGreater(float(quad.imag), 0.0)

    # Read-only cross-check with existing scalar Helmholtz operator (mu = 1, mu_inv = 1).
    helm = get_operator("fdfd.fdfd_helmholtz_3d", "numpy")
    nx, ny, nz = 5, 4, 16
    zz = np.arange(nz, dtype=np.float64)[None, None, :] * (2.0 * np.pi / nz)
    ex = np.broadcast_to(np.exp(1j * 2.0 * zz), (nx, ny, nz)).astype(np.complex128).copy()
    field = np.zeros((3, nx, ny, nz), dtype=np.complex128)
    field[0] = ex
    mu1 = np.ones((nx, ny, nz), dtype=np.float64)
    eps1 = np.broadcast_to((1.5 + 0.1 * np.arange(nz))[None, None, :], (nx, ny, nz)).astype(np.float64).copy()
    sig1 = np.full((nx, ny, nz), 0.2, dtype=np.float64)
    sp = [0.8, 1.0, 0.9]
    mo = call128(field=field, epsilon=eps1, sigma=sig1, mu_inv=mu1, spacing=sp, omega=1.3)
    u = np.stack((ex.real, ex.imag), axis=0).astype(np.float64)
    lu = helm(u=u, epsilon=eps1, sigma=sig1, spacing=sp, omega=1.3, mu=1.0)
    np.testing.assert_allclose(mo[0].real, lu[0], rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(mo[0].imag, lu[1], rtol=2e-12, atol=2e-12)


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
