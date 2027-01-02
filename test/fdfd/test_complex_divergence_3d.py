"""Independent reference, physical checks and NumPy/CUDA tests for fdfd.complex_divergence_3d."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case

from . import case_complex_divergence_3d as cases

NAME = 'complex_divergence_3d'
OP = 'fdfd.complex_divergence_3d'
TOL = {np.dtype('complex64'): 3e-5, np.dtype('complex128'): 2e-12}
SEEDS = (20261230, 20261231, 20261232)
EXTRA_SHAPES = [(3, 1, 5), (5, 7, 1), (17, 19, 23)]


def _tolerance(dtype):
    return TOL[np.dtype(dtype)]


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    tol = _tolerance(expected.dtype)
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _host(a):
    return a if isinstance(a, np.ndarray) else a.get()


def _unaligned_like(v):
    raw = np.empty(v.nbytes + 16, dtype=np.uint8)
    arr = raw[1:1 + v.nbytes].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr

def _curl128(e, spacing):
    nx, ny, nz = e.shape[1:]
    hx, hy, hz = (float(v) for v in spacing)
    ip = (np.arange(nx) + 1) % nx
    jp = (np.arange(ny) + 1) % ny
    kp = (np.arange(nz) + 1) % nz
    out = np.empty((3, nx, ny, nz), dtype=np.complex128)
    out[0] = (e[2][:, jp, :] - e[2]) / hy - (e[1][:, :, kp] - e[1]) / hz
    out[1] = (e[0][:, :, kp] - e[0]) / hz - (e[2][ip, :, :] - e[2]) / hx
    out[2] = (e[1][ip, :, :] - e[1]) / hx - (e[0][:, jp, :] - e[0]) / hy
    return out


def cpu_reference(arrays, params):
    """Independent vectorized forward divergence; shape (nx,ny,nz), flux dtype."""
    flux = np.asarray(arrays['flux'])
    f = flux.astype(np.complex128)
    nx, ny, nz = f.shape[1:]
    hx, hy, hz = (float(v) for v in params['spacing'])
    ip = (np.arange(nx) + 1) % nx
    jp = (np.arange(ny) + 1) % ny
    kp = (np.arange(nz) + 1) % nz
    out = ((f[0][ip, :, :] - f[0]) / hx
           + (f[1][:, jp, :] - f[1]) / hy
           + (f[2][:, :, kp] - f[2]) / hz)
    return np.ascontiguousarray(out, dtype=flux.dtype)


def physical_checks():
    sp = [0.7, 1.1, 0.9]
    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        flux = np.zeros((3, 2, 1, 1), dtype=dt)
        flux[0, 0, 0, 0] = 1.0
        flux[0, 1, 0, 0] = 1j
        expected = np.zeros((2, 1, 1), dtype=dt)
        expected[0, 0, 0] = -1.0 + 1.0j
        expected[1, 0, 0] = 1.0 - 1.0j
        yield Case('div-phase-' + dtype, {'flux': flux}, {'spacing': [1.0, 1.0, 1.0]}), expected

        shape = (3, 4, 5)
        c = np.array([1.0 - 2.0j, -0.5 - 0.25j, 2.0 + 1.5j], dtype=dt)
        flux = np.ascontiguousarray(np.broadcast_to(c[:, None, None, None], (3, *shape)), dtype=dt)
        yield (Case('div-constant-' + dtype, {'flux': flux}, {'spacing': sp}),
               np.zeros(shape, dtype=dt))

        for tag_shape, cshape in (('free', (5, 6, 4)), ('xdeg', (1, 5, 4))):
            rng = np.random.default_rng(501 if dtype == 'complex64' else 502)
            e128 = rng.standard_normal((3, *cshape)) + 1j * rng.standard_normal((3, *cshape))
            ce = _curl128(e128, sp)
            flux_dc = np.ascontiguousarray(ce, dtype=dt)
            yield (Case('div-curl-zero-' + tag_shape + '-' + dtype,
                        {'flux': flux_dc}, {'spacing': sp}), np.zeros(cshape, dtype=dt))

        fshape = (8, 6, 4)
        mode = (2, 3, 1)
        fsp = [0.7, 1.1, 0.9]
        ii = np.arange(fshape[0])[:, None, None]
        jj = np.arange(fshape[1])[None, :, None]
        kk = np.arange(fshape[2])[None, None, :]
        basis = np.exp(2j * np.pi * (mode[0] * ii / fshape[0] + mode[1] * jj / fshape[1] + mode[2] * kk / fshape[2]))
        hat = np.array([0.8 - 0.3j, -0.5 + 1.2j, 1.1 + 0.4j], dtype=np.complex128)
        f128 = hat[:, None, None, None] * basis[None, ...]
        ffield = np.ascontiguousarray(f128, dtype=dt)
        lam = sum((np.exp(2j * np.pi * mode[a] / fshape[a]) - 1.0) / fsp[a] * hat[a] for a in range(3))
        sexp = (lam * basis).astype(dt)
        yield Case('div-fourier-' + dtype, {'flux': ffield}, {'spacing': fsp}), sexp


def _bad_inputs(base_arrays, base_params):
    b = base_arrays['flux']
    items = []
    for bad_arr in (b.real, b.astype(np.float64), b[0], b[None], b[:2],
                    np.empty((3, 4, 5, 0), dtype=b.dtype),
                    np.empty((3, 0, 5, 6), dtype=b.dtype),
                    b[..., ::-1], np.asfortranarray(b), _unaligned_like(b),
                    'not-an-array', 1.0, None):
        items.append((dict(base_arrays, flux=bad_arr), dict(base_params)))
    sp_list = [None, 1.0, [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [[1.0], [2.0], [3.0]],
               (0, 1, 1), (-0.5, 1, 1), (np.nan, 1, 1), (np.inf, 1, 1), (-np.inf, 1, 1),
               (True, 1, 1), (np.bool_(True), 1, 1), ('0.5', 1, 1), (1 + 2j, 1, 1)]
    if b.dtype == np.dtype('complex64'):
        sp_list.extend([(1e-99, 1, 1), (1e300, 1, 1)])
    for bad_sp in sp_list:
        items.append((dict(base_arrays), {'spacing': bad_sp}))
    return items


def _extra_physics(test, fn, xp):
    for dtype in ('complex64', 'complex128'):
        c1 = cases.make((4, 5, 6), dtype, 61, cases.PARAMS)
        c2 = cases.make((4, 5, 6), dtype, 62, cases.PARAMS)
        alpha = c1.arrays['flux'].dtype.type(0.9 + 1.1j)
        beta = c1.arrays['flux'].dtype.type(-1.2 + 0.3j)
        comb = np.ascontiguousarray(alpha * c1.arrays['flux'] + beta * c2.arrays['flux'], dtype=c1.arrays['flux'].dtype)
        d1 = {k: xp.asarray(v) for k, v in c1.arrays.items()}
        d2 = {k: xp.asarray(v) for k, v in c2.arrays.items()}
        dc = {'flux': xp.asarray(comb)}
        lhs = _host(fn(**dc, **c1.params))
        o1 = _host(fn(**d1, **c1.params)).astype(np.complex128)
        o2 = _host(fn(**d2, **c2.params)).astype(np.complex128)
        ref = (complex(alpha) * o1 + complex(beta) * o2).astype(c1.arrays['flux'].dtype)
        _assert_close(test, lhs, ref)

        # Adjoint identity <D F, psi> = -<F, G^- psi> on a non-cubic periodic grid.
        f = c1.arrays['flux']
        rng = np.random.default_rng(71)
        psi = np.ascontiguousarray(rng.standard_normal((4, 5, 6)) + 1j * rng.standard_normal((4, 5, 6)), dtype=np.dtype(dtype))
        out_d = _host(fn(flux=xp.asarray(f), **c1.params)).astype(np.complex128)
        nx, ny, nz = psi.shape
        sp = c1.params['spacing']
        im = (np.arange(nx) - 1) % nx
        jm = (np.arange(ny) - 1) % ny
        km = (np.arange(nz) - 1) % nz
        p128 = psi.astype(np.complex128)
        g_minus = np.empty((3, nx, ny, nz), dtype=np.complex128)
        g_minus[0] = (p128 - p128[im, :, :]) / sp[0]
        g_minus[1] = (p128 - p128[:, jm, :]) / sp[1]
        g_minus[2] = (p128 - p128[:, :, km]) / sp[2]
        f128 = f.astype(np.complex128)
        lhs = np.sum(np.conj(out_d) * p128)
        rhs = -np.sum(np.conj(f128) * g_minus)
        scale = (np.sqrt(np.sum(np.abs(out_d) ** 2) * np.sum(np.abs(p128) ** 2))
                 + np.sqrt(np.sum(np.abs(f128) ** 2) * np.sum(np.abs(g_minus) ** 2)))
        _check_inner(test, lhs, rhs, float(scale), dtype)


def _check_inner(test, lhs, rhs, scale, dtype):
    test.assertTrue(np.isfinite(lhs) and np.isfinite(rhs))
    tol = _tolerance(dtype)
    test.assertLessEqual(abs(lhs - rhs), tol * max(scale, 1.0))


class OperatorTests(unittest.TestCase):
    def test_case_metadata(self):
        self.assertEqual(len(cases.CASES), 3)
        self.assertEqual(len(cases.SMALL), 3)
        self.assertTrue(all(isinstance(s, tuple) and len(s) == 3 for s in cases.CASES))
        self.assertTrue(all(n >= 1 for s in cases.CASES for n in s))
        self.assertEqual(cases.DTYPES, ('complex64', 'complex128'))
        self.assertIsInstance(cases.PARAMS, dict)
        json.dumps(cases.PARAMS)
        from emkernels.registry import list_implementations, list_operators
        self.assertIn(OP, list_operators('fdfd'))
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))

    def test_physical_checks_numpy(self):
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'numpy')
        count = 0
        for case, expected in physical_checks():
            count += 1
            self.assertIsInstance(case, Case)
            before = {k: v.tobytes() for k, v in case.arrays.items()}
            with self.subTest(name=case.name):
                out = fn(**case.arrays, **case.params)
                self.assertTrue(out.flags.c_contiguous)
                _assert_close(self, out, expected)
                ref = cpu_reference(case.arrays, case.params)
                self.assertEqual(ref.shape, expected.shape)
                self.assertEqual(ref.dtype, expected.dtype)
                _assert_close(self, ref, expected)
                for key, value in case.arrays.items():
                    self.assertEqual(value.tobytes(), before[key])
                    self.assertFalse(np.shares_memory(out, value))
        self.assertGreater(count, 0)

    def test_numpy_shapes_and_oracle(self):
        from emkernels import fdfd
        from emkernels.registry import get_operator
        calls = (get_operator(OP, 'numpy'),
                 get_operator(OP, 'numpy', 'numpy_roll'),
                 getattr(fdfd, NAME))
        for dtype in cases.DTYPES:
            for index, shape in enumerate(list(cases.SMALL) + EXTRA_SHAPES):
                case = cases.make(shape, dtype, 700 + index, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                self.assertIn(expected.ndim, (3, 4))
                self.assertEqual(expected.dtype, np.dtype(dtype))
                for fn in calls:
                    with self.subTest(shape=shape, dtype=dtype):
                        before = {k: v.tobytes() for k, v in case.arrays.items()}
                        out = fn(**case.arrays, **case.params)
                        _assert_close(self, out, expected)
                        self.assertTrue(out.flags.c_contiguous)
                        for key, value in case.arrays.items():
                            self.assertEqual(value.tobytes(), before[key])
                            self.assertFalse(np.shares_memory(out, value))

    def test_numpy_real_cases(self):
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'numpy')
        plan = [(cases.CASES[i], 'complex64', SEEDS[i]) for i in range(3)]
        plan.append((cases.CASES[0], 'complex128', SEEDS[0] + 100))
        for shape, dtype, seed in plan:
            case = cases.make(shape, dtype, seed, cases.PARAMS)
            with self.subTest(shape=shape, dtype=dtype):
                out = fn(**case.arrays, **case.params)
                _assert_close(self, out, cpu_reference(case.arrays, case.params))

    def test_contract_numpy(self):
        from emkernels import fdfd
        from emkernels.registry import get_operator
        public = getattr(fdfd, NAME)
        f = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            base = cases.make((4, 5, 6), dtype, 910, cases.PARAMS)
            for arrays, params in _bad_inputs(base.arrays, base.params):
                with self.subTest(dtype=dtype, params=params):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, **params)
                    with self.assertRaises((TypeError, ValueError)):
                        public(**arrays, **params)
        good = cases.make((4, 5, 6), 'complex64', 911, cases.PARAMS)
        with self.assertRaises(ValueError):
            public(**good.arrays, **good.params, backend='not-a-backend')
        with self.assertRaises(ValueError):
            public(**good.arrays, **good.params, implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            public(**good.arrays, **good.params, implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'not-a-backend')
        # A numpy implementation id must not run on CUDA arrays or vice versa.
        with self.assertRaises(ValueError):
            public(**good.arrays, **good.params, backend='numpy', implementation='cuda_b256')

    def test_numpy_extra_physics(self):
        from emkernels.registry import get_operator
        _extra_physics(self, get_operator(OP, 'numpy'), np)


class CudaOperatorTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_precision_and_physical(self):
        import cupy as cp
        from emkernels import fdfd
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'cuda')
        fn_b = get_operator(OP, 'cuda', 'cuda_b256')
        public = getattr(fdfd, NAME)
        stream = cp.cuda.Stream(non_blocking=True)
        for case, expected in physical_checks():
            before = {k: v.copy() for k, v in case.arrays.items()}
            with stream:
                device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = fn(**device, **case.params)
            stream.synchronize()
            with self.subTest(name=case.name):
                self.assertIsInstance(out, cp.ndarray)
                _assert_close(self, cp.asnumpy(out), expected)
                for key, value in device.items():
                    np.testing.assert_array_equal(value.get(), before[key])
                    self.assertFalse(cp.may_share_memory(out, value))
        for dtype in cases.DTYPES:
            for index, shape in enumerate(list(cases.SMALL) + EXTRA_SHAPES):
                case = cases.make(shape, dtype, 1500 + index, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                with stream:
                    device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    outputs = [fn(**device, **case.params),
                               fn_b(**device, **case.params),
                               public(**device, **case.params)]
                stream.synchronize()
                for out in outputs:
                    with self.subTest(shape=shape, dtype=dtype):
                        self.assertIsInstance(out, cp.ndarray)
                        self.assertEqual(out.dtype, cp.dtype(dtype))
                        _assert_close(self, cp.asnumpy(out), expected)
                        for key, value in device.items():
                            self.assertFalse(cp.may_share_memory(out, value))
                for key, value in device.items():
                    np.testing.assert_array_equal(value.get(), before[key])

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_real_cases_both_precisions(self):
        import cupy as cp
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'cuda')
        for dtype in cases.DTYPES:
            for i, shape in enumerate(cases.CASES):
                seed = SEEDS[i] if dtype == 'complex64' else SEEDS[i] + 100
                case = cases.make(shape, dtype, seed, cases.PARAMS)
                device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = fn(**device, **case.params)
                with self.subTest(shape=shape, dtype=dtype):
                    _assert_close(self, cp.asnumpy(out), cpu_reference(case.arrays, case.params))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'cuda')
        case = cases.make((4, 5, 6), 'complex64', 1777, cases.PARAMS)
        device = {k: cp.asarray(v) for k, v in case.arrays.items()}
        with self.assertRaises((TypeError, ValueError)):
            get_operator(OP, 'numpy')(**device, **case.params)
        bad = dict(device)
        key = next(iter(bad))
        bad[key] = device[key][..., ::-1]
        with self.assertRaises((TypeError, ValueError)):
            fn(**bad, **case.params)
        with self.assertRaises((TypeError, ValueError)):
            fn(**device, **dict(case.params, spacing=[0.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'missing-impl')
        stream = cp.cuda.Stream(non_blocking=True)
        expected = cpu_reference(case.arrays, case.params)
        with stream:
            out = fn(**device, **case.params)
        stream.synchronize()
        _assert_close(self, cp.asnumpy(out), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_extra_physics(self):
        import cupy as cp
        from emkernels.registry import get_operator
        _extra_physics(self, get_operator(OP, 'cuda'), cp)


if __name__ == '__main__':
    unittest.main()
