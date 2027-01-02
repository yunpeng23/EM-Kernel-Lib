"""Independent reference, physical checks and NumPy/CUDA tests for fdfd.fdfd_adjoint_operator_3d."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case

from . import case_fdfd_adjoint_operator_3d as cases

NAME = 'fdfd_adjoint_operator_3d'
OP = 'fdfd.fdfd_adjoint_operator_3d'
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

def _fwd_curl128(e, spacing):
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


def _bwd_curl128(w, spacing):
    nx, ny, nz = w.shape[1:]
    hx, hy, hz = (float(v) for v in spacing)
    im = (np.arange(nx) - 1) % nx
    jm = (np.arange(ny) - 1) % ny
    km = (np.arange(nz) - 1) % nz
    out = np.empty((3, nx, ny, nz), dtype=np.complex128)
    out[0] = (w[2] - w[2][:, jm, :]) / hy - (w[1] - w[1][:, :, km]) / hz
    out[1] = (w[0] - w[0][:, :, km]) / hz - (w[2] - w[2][im, :, :]) / hx
    out[2] = (w[1] - w[1][im, :, :]) / hx - (w[0] - w[0][:, jm, :]) / hy
    return out


def cpu_forward_ref(arrays, params):
    """Independent complex128 forward Maxwell operator A (loss sign +i omega sigma)."""
    e = np.asarray(arrays['field']).astype(np.complex128)
    w = np.asarray(arrays['mu_inv']).astype(np.float64)[None, ...] * _fwd_curl128(e, params['spacing'])
    k_part = _bwd_curl128(w, params['spacing'])
    omega = float(params['omega'])
    eps = np.asarray(arrays['epsilon']).astype(np.float64)
    sigma = np.asarray(arrays['sigma']).astype(np.float64)
    mass = (-omega * omega * eps + 1j * omega * sigma)[None, ...] * e
    return k_part + mass


def cpu_reference(arrays, params):
    """Independent complex128 Hermitian adjoint A^dag, cast to input field dtype."""
    e = np.asarray(arrays['field']).astype(np.complex128)
    w = np.asarray(arrays['mu_inv']).astype(np.float64)[None, ...] * _fwd_curl128(e, params['spacing'])
    k_part = _bwd_curl128(w, params['spacing'])
    omega = float(params['omega'])
    eps = np.asarray(arrays['epsilon']).astype(np.float64)
    sigma = np.asarray(arrays['sigma']).astype(np.float64)
    mass = (-omega * omega * eps - 1j * omega * sigma)[None, ...] * e
    out = k_part + mass
    return np.ascontiguousarray(out, dtype=np.asarray(arrays['field']).dtype)


def _hand_materials(shape, dtype):
    real = np.float32 if dtype == 'complex64' else np.float64
    eps = np.full(shape, 2.0, dtype=real)
    sigma = np.full(shape, 0.5, dtype=real)
    mu_inv = np.full(shape, 1.0, dtype=real)
    return eps, sigma, mu_inv


def physical_checks():
    """Analytic and adjoint-physics (Case, expected) pairs for both precisions."""
    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        eps, sigma, mu_inv = _hand_materials((2, 2, 2), dtype)
        f1 = np.zeros((3, 2, 2, 2), dtype=dt)
        f1[0] = 1.0
        exp1 = np.zeros_like(f1)
        exp1[0] = -2.0 - 0.5j
        yield (Case('adj-const-x-' + dtype,
                    {'field': f1, 'epsilon': eps.copy(), 'sigma': sigma.copy(), 'mu_inv': mu_inv.copy()},
                    {'spacing': [1.0, 1.0, 1.0], 'omega': 1.0}), exp1)

        f2 = np.zeros((3, 2, 2, 2), dtype=dt)
        f2[1] = 1j
        exp2 = np.zeros_like(f2)
        exp2[1] = 0.5 - 2.0j
        yield (Case('adj-const-iy-' + dtype,
                    {'field': f2, 'epsilon': eps.copy(), 'sigma': sigma.copy(), 'mu_inv': mu_inv.copy()},
                    {'spacing': [0.7, 1.1, 0.9], 'omega': 1.0}), exp2)

        for tag, shape, omega in (('lossless', (4, 5, 3), 0.8), ('lossy', (3, 4, 5), 1.7),
                                  ('degenerate', (1, 2, 3), 0.8)):
            c = cases.make(shape, dtype, 811 if tag == 'lossless' else (812 if tag == 'lossy' else 813),
                           {'spacing': [0.7, 1.1, 0.9], 'omega': omega})
            if tag == 'lossless':
                c.arrays['sigma'].fill(0)
                expected = cpu_forward_ref(c.arrays, c.params).astype(dt)
            else:
                expected = cpu_reference(c.arrays, c.params)
            yield Case('adj-' + tag + '-' + dtype, c.arrays, c.params), expected


def _bad_inputs(base_arrays, base_params):
    b = base_arrays['field']
    other = np.float64 if b.dtype == np.dtype('complex64') else np.float32
    items = []

    def add(field=None, mat_key=None, mat_val=None, sp=None, omega=None):
        a = dict(base_arrays)
        if field is not None:
            a['field'] = field
        if mat_key is not None:
            a[mat_key] = mat_val
        p = dict(base_params)
        if sp is not None:
            p['spacing'] = sp
        if omega is not None:
            p['omega'] = omega
        items.append((a, p))

    for bad_field in (b.real, b.astype(np.complex64 if b.dtype == np.complex128 else np.complex128),
                      b[0], b[None], b[..., ::-1], np.asfortranarray(b), _unaligned_like(b), 'bad-field'):
        add(field=bad_field)
    items.append((dict(base_arrays, field=None), dict(base_params)))
    eps = base_arrays['epsilon']
    sig = base_arrays['sigma']
    mu = base_arrays['mu_inv']
    mat_variants = {
        'epsilon': [eps.astype(np.complex64), eps.astype(other), eps[:-1], eps[..., :-1], eps.T,
                    _unaligned_like(eps), np.asfortranarray(eps)],
        'sigma': [sig.astype(np.complex64), sig.astype(other), sig[:-1], sig.T],
        'mu_inv': [mu.astype(np.complex64), mu.astype(other), mu[:-1], mu.T],
    }
    for key, values in mat_variants.items():
        for val in values:
            add(mat_key=key, mat_val=val)
    # Mixed field precision (materials remain at original real precision).
    add(field=b.astype(np.complex128 if b.dtype == np.complex64 else np.complex64))
    for bad_sp in (1.0, [1.0, 2.0], [1.0, 2.0, 3.0, 4.0], (0, 1, 1), (-1, 1, 1),
                   (np.nan, 1, 1), (np.inf, 1, 1), (True, 1, 1), ('0.7', 1, 1)):
        add(sp=bad_sp)
    items.append((dict(base_arrays), {'spacing': None, 'omega': base_params['omega']}))
    for bad_om in (0, -0.5, np.nan, np.inf, -np.inf, True, np.bool_(True), '0.8', 1 + 2j, 0.0):
        items.append((dict(base_arrays), {'spacing': base_params['spacing'], 'omega': bad_om}))
    return items


def _extra_physics(test, fn, xp):
    for dtype in ('complex64', 'complex128'):
        cu = cases.make((5, 6, 7), dtype, 901, cases.PARAMS)
        cv = cases.make((5, 6, 7), dtype, 902, cases.PARAMS)
        cv.arrays['epsilon'] = cu.arrays['epsilon'].copy()
        cv.arrays['sigma'] = cu.arrays['sigma'].copy()
        cv.arrays['mu_inv'] = cu.arrays['mu_inv'].copy()
        tol = _tolerance(dtype)
        # <A u, v> = <u, A^dag v> with independent forward reference A and candidate A^dag.
        u_host = cu.arrays['field']
        v_host = cv.arrays['field']
        mats_v = {k: xp.asarray(v) for k, v in cv.arrays.items()}
        mats_v['field'] = xp.asarray(v_host)
        adj_v = _host(fn(**mats_v, **cv.params)).astype(np.complex128)
        au = cpu_forward_ref({'field': u_host, **{k: v for k, v in cu.arrays.items() if k != 'field'}}, cu.params)
        lhs = np.sum(np.conj(au) * v_host.astype(np.complex128))
        rhs = np.sum(np.conj(u_host.astype(np.complex128)) * adj_v)
        scale = float(np.sqrt(np.sum(np.abs(au) ** 2) * np.sum(np.abs(v_host) ** 2)))
        _check_inner(test, lhs, rhs, scale, dtype)

        # Loss quadratic form Im <E, A^dag E> = -omega sum(sigma |E|^2) <= 0.
        mats_e = {k: xp.asarray(v) for k, v in cu.arrays.items()}
        out_e = _host(fn(**mats_e, **cu.params)).astype(np.complex128)
        e128 = u_host.astype(np.complex128)
        q = np.sum(np.conj(e128) * out_e)
        e2 = e128.real ** 2 + e128.imag ** 2
        sig64 = cu.arrays['sigma'].astype(np.float64)
        eps64 = cu.arrays['epsilon'].astype(np.float64)
        omega = float(cu.params['omega'])
        im_expected = -omega * float(np.sum(sig64 * e2))
        qscale = float(np.sum((omega * omega * eps64 + omega * sig64) * e2))
        test.assertLessEqual(abs(q.imag - im_expected), tol * max(qscale, 1.0))

        # Lossless self-adjointness: candidate H is Hermitian when sigma = 0.
        cu0 = cases.make((4, 5, 6), dtype, 905, cases.PARAMS)
        cu0.arrays['sigma'].fill(0)
        cv0 = cases.make((4, 5, 6), dtype, 906, cu0.params)
        cv0.arrays['epsilon'] = cu0.arrays['epsilon'].copy()
        cv0.arrays['sigma'] = cu0.arrays['sigma'].copy()
        cv0.arrays['mu_inv'] = cu0.arrays['mu_inv'].copy()
        cv0.arrays['sigma'].fill(0)
        hu = _host(fn(**{k: xp.asarray(v) for k, v in cu0.arrays.items()}, **cu0.params)).astype(np.complex128)
        hv = _host(fn(**{k: xp.asarray(v) for k, v in cv0.arrays.items()}, **cv0.params)).astype(np.complex128)
        u128 = cu0.arrays['field'].astype(np.complex128)
        v128 = cv0.arrays['field'].astype(np.complex128)
        left = np.sum(np.conj(hu) * v128)
        right_conj = np.conj(np.sum(np.conj(hv) * u128))
        herm_scale = float(np.sqrt(np.sum(np.abs(hu) ** 2) * np.sum(np.abs(v128) ** 2))
                           + np.sqrt(np.sum(np.abs(hv) ** 2) * np.sum(np.abs(u128) ** 2)))
        test.assertLessEqual(abs(left - right_conj), tol * max(herm_scale, 1.0))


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
