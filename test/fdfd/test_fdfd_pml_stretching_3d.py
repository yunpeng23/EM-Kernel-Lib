"""Independent vectorized CPU reference, physical checks and contract tests."""
import json
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations, list_operators
from emkernels.workloads import Case
from emkernels.ops.fdfd.fdfd_pml_stretching_3d import fdfd_pml_stretching_3d as direct_call
from . import case_fdfd_pml_stretching_3d as cases

NAME = 'fdfd_pml_stretching_3d'
OP = 'fdfd.' + NAME
ARRAY_KEYS = ('field', 'sigma_pml', 'kappa')
PARAM_KEYS = ('omega', 'eps0')
TOL = {'complex64': 3e-5, 'complex128': 2e-12}


def _tolerance(dtype):
    return TOL[np.dtype(dtype).name]


def cpu_reference(arrays, params):
    """Independent vectorized complex128 PML inverse-stretching oracle."""
    field = arrays['field']
    dtype = field.dtype
    f = np.asarray(field, dtype=np.complex128)
    sp = np.asarray(arrays['sigma_pml'], dtype=np.float64)
    kappa = np.asarray(arrays['kappa'], dtype=np.float64)
    w = float(params['omega'])
    eps0 = float(params['eps0'])
    s = kappa - 1j * (sp / (w * eps0))
    out = f / s
    return np.array(out, dtype=dtype, order='C', copy=True)


def _case(name, arrays, params):
    clean = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    return Case(name, clean, dict(params))


def physical_checks():
    """Identity, inverse-stretch, modulus bound and passive sign cases."""
    examples = [
        ('pml-hand', [1 + 0j, 1j, 1 + 1j], [1, 1, 1], [1, 1, 1], 1.0, 1.0,
         [0.5 + 0.5j, -0.5 + 0.5j, 1j]),
        ('pml-identity', [3 - 4j, -2 + 0.5j, 1.25 - 0.75j], [0, 0, 0], [1, 1, 1], 2.5, 1.0,
         [3 - 4j, -2 + 0.5j, 1.25 - 0.75j]),
        ('pml-kappa-only', [4 + 2j, 8 - 4j, -5 + 10j], [0, 0, 0], [2, 4, 5], 1.5, 2.0,
         [2 + 1j, 2 - 1j, -1 + 2j]),
        ('pml-passive-decay', [2 + 0j, 5 + 0j, 10 + 0j], [2, 2, 2], [1, 1, 1], 1.0, 1.0,
         [0.4 + 0.8j, 1 + 2j, 2 + 4j]),
    ]
    for name, f_vals, sp_vals, k_vals, omega, eps0, out_vals in examples:
        for dtype in (np.complex64, np.complex128):
            field = np.asarray(f_vals, dtype=dtype).reshape(3, 1, 1, 1)
            real = field.real.dtype
            arrays = {
                'field': np.ascontiguousarray(field),
                'sigma_pml': np.asarray(sp_vals, dtype=real).reshape(3, 1, 1, 1).copy(),
                'kappa': np.asarray(k_vals, dtype=real).reshape(3, 1, 1, 1).copy(),
            }
            expected = np.array(np.asarray(out_vals, dtype=dtype).reshape(3, 1, 1, 1))
            tag = np.dtype(dtype).name
            yield Case(name + '-' + tag, arrays, {'omega': float(omega), 'eps0': float(eps0)}), expected
    # Physical vacuum eps0 with frequency-scaled conductivity (r = sigma/(omega*eps0) ~ 1).
    for dtype in (np.complex64, np.complex128):
        real = np.float32 if dtype == np.complex64 else np.float64
        omega = 1.0e9
        eps0 = 8.8541878128e-12
        sigma_val = float(real(omega * eps0))
        field = np.full((3, 1, 1, 1), 1.0 + 2.0j, dtype=dtype)
        kappa = np.full((3, 1, 1, 1), 2.0, dtype=real)
        sigma = np.full((3, 1, 1, 1), sigma_val, dtype=real)
        arrays = {'field': field, 'sigma_pml': sigma, 'kappa': kappa}
        r = float(sigma_val) / (omega * eps0)
        expected = np.full((3, 1, 1, 1), complex((1.0 + 2.0j) / (2.0 - 1j * r)), dtype=dtype)
        yield Case('pml-vacuum-eps0-' + np.dtype(dtype).name, arrays,
                   {'omega': omega, 'eps0': eps0}), expected



def _unaligned(v):
    raw = np.empty(v.nbytes + v.itemsize, dtype=np.uint8)
    arr = raw[1:1 + v.nbytes].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr


class OperatorTests(unittest.TestCase):
    def _assert_result(self, out, expected, inputs, xp):
        self.assertEqual(tuple(out.shape), tuple(expected.shape))
        self.assertEqual(np.dtype(out.dtype), np.dtype(expected.dtype))
        self.assertTrue(bool(out.flags.c_contiguous))
        host = out if xp is np else out.get()
        self.assertTrue(bool(np.isfinite(host).all()))
        tol = _tolerance(expected.dtype)
        np.testing.assert_allclose(host, expected, rtol=tol, atol=tol)
        for value in inputs.values():
            if xp is np:
                self.assertFalse(np.shares_memory(out, value))
            else:
                self.assertFalse(bool(xp.may_share_memory(out, value)))

    def _check_host_case(self, call, case, expected):
        before = {k: v.tobytes() for k, v in case.arrays.items()}
        out = call(**case.arrays, **case.params)
        self._assert_result(out, expected, case.arrays, np)
        for key, value in case.arrays.items():
            self.assertEqual(value.tobytes(), before[key], 'input modified: ' + key)

    def test_case_metadata(self):
        self.assertIsInstance(cases.CASES, list)
        self.assertEqual(len(cases.CASES), 3)
        for shape in cases.CASES:
            self.assertIsInstance(shape, tuple)
            self.assertEqual(len(shape), 3)
        self.assertEqual(len(cases.SMALL), 3)
        self.assertEqual(cases.DTYPES, ('complex64', 'complex128'))
        self.assertIsInstance(cases.PARAMS, dict)
        json.dumps(cases.PARAMS)
        self.assertIn(OP, list_operators('fdfd'))
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))

    def test_physical_checks_numpy(self):
        default_call = get_operator(OP, 'numpy')
        explicit_call = get_operator(OP, 'numpy', 'numpy_roll')
        count = 0
        for case, expected in physical_checks():
            count += 1
            self.assertIsInstance(case, Case)
            self.assertEqual(set(case.arrays), set(ARRAY_KEYS))
            self.assertEqual(set(case.params), set(PARAM_KEYS))
            field_arr = case.arrays['field'] if 'field' in case.arrays else case.arrays['current']
            self.assertEqual(expected.dtype, field_arr.dtype)
            self.assertEqual(expected.shape, field_arr.shape)
            for call in (default_call, explicit_call, direct_call):
                self._check_host_case(call, case, expected)
            ref = cpu_reference(case.arrays, case.params)
            self.assertEqual(ref.dtype, expected.dtype)
            np.testing.assert_allclose(ref, expected, rtol=_tolerance(expected.dtype), atol=_tolerance(expected.dtype))
        self.assertGreater(count, 0)

    def test_real_shapes_numpy(self):
        shapes = list(cases.SMALL) + [(3, 1, 5), (5, 7, 1)] + list(cases.CASES)
        for dtype in cases.DTYPES:
            for index, shape in enumerate(shapes):
                case = cases.make(shape, dtype, 20261230 + index, cases.PARAMS)
                self.assertIsInstance(case, Case)
                self.assertEqual(set(case.arrays), set(ARRAY_KEYS))
                self.assertEqual(set(case.params), set(PARAM_KEYS))
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(expected.dtype, np.dtype(dtype))
                self.assertEqual(expected.shape, (3,) + tuple(shape))
                self.assertTrue(bool(np.isfinite(case.arrays['field']).all()))
                self.assertTrue(bool(np.all(case.arrays['sigma_pml'] >= 0)))
                self.assertTrue(bool(np.all(case.arrays['kappa'] >= 1)))
                self.assertEqual(case.arrays['sigma_pml'].shape, case.arrays['field'].shape)
                self.assertEqual(case.arrays['kappa'].shape, case.arrays['field'].shape)
                for call in (get_operator(OP, 'numpy'),
                             get_operator(OP, 'numpy', 'numpy_roll'),
                             direct_call):
                    self._check_host_case(call, case, expected)
                explicit = direct_call(**case.arrays, **case.params,
                                       backend='numpy', implementation='default')
                self._assert_result(explicit, expected, case.arrays, np)

    def test_algebraic_identities_numpy(self):
        f = get_operator(OP, 'numpy')
        tol = 3e-5
        case = cases.make((6, 5, 4), 'complex64', 4141, cases.PARAMS)
        out1 = f(**case.arrays, **case.params)
        np.testing.assert_allclose(out1, cpu_reference(case.arrays, case.params), rtol=tol, atol=tol)
        # Modulus attenuation bound |out_a| <= |F_a| / kappa_a (kappa >= 1, sigma >= 0).
        out_abs = np.abs(out1)
        bound = np.abs(case.arrays['field']) / case.arrays['kappa']
        self.assertTrue(bool((out_abs <= bound * (1.0 + tol) + 1e-6).all()))
        # sigma_pml = 0 reduces to pure real scaling by 1/kappa.
        zero_sp = dict(case.arrays, sigma_pml=np.zeros_like(case.arrays['sigma_pml']))
        scaled = f(**zero_sp, **case.params)
        expected_scaled = (case.arrays['field'].astype(np.complex128)
                           / case.arrays['kappa'].astype(np.float64)).astype(np.complex64)
        np.testing.assert_allclose(scaled, expected_scaled, rtol=tol, atol=tol)


    def test_contract_numpy(self):
        base = cases.make((4, 5, 6), 'complex64', 99, cases.PARAMS).arrays
        f = direct_call

        def check_bad(call_arrays, call_params, kwargs=None):
            extra = kwargs or {}
            with self.assertRaises((TypeError, ValueError)):
                f(**call_arrays, **call_params, **extra)

        for pkey in PARAM_KEYS:
            bad_values = [0, -1, -0.25, np.nan, np.inf, -np.inf, True, False,
                          np.bool_(True), '0.8', 1 + 0j, None, [1.0], 1e-99, 1e300]
            for bad in bad_values:
                params = dict(cases.PARAMS)
                params[pkey] = bad
                check_bad(base, params)

        for valid_params in (dict(cases.PARAMS), {k: 2 for k in PARAM_KEYS}):
            out = f(**base, **valid_params)
            ref_params = {k: float(v) for k, v in valid_params.items()}
            self._assert_result(out, cpu_reference(base, ref_params), base, np)
        # Positive numpy float64 scalar is accepted for either real precision.
        scalar_params = {k: np.float64(v) for k, v in cases.PARAMS.items()}
        self._assert_result(f(**base, **scalar_params),
                            cpu_reference(base, {k: float(v) for k, v in scalar_params.items()}),
                            base, np)

        for key in ARRAY_KEYS:
            v = base[key]
            if v.dtype.kind == 'c':
                bad_dtypes = (np.float32, np.float64, np.complex128, np.int32)
            else:
                bad_dtypes = (np.float64, np.complex64, np.int32)
            candidates_bad = [
                v.astype(dt) for dt in bad_dtypes
            ] + [
                v.astype(np.float16),
                v[..., ::-1],
                v[..., :3],
                np.empty((0,) + v.shape[1:], dtype=v.dtype),
                np.empty(v.shape[:-1] + (0,), dtype=v.dtype),
                v[None, ...],
                v.reshape(-1),
                _unaligned(v),
                None,
                1.0,
                v.tolist(),
            ]
            if key == 'field' or key == 'current':
                candidates_bad.extend([v[:2], v[:1]])
            for bad in candidates_bad:
                modified = dict(base)
                modified[key] = bad
                with self.subTest(key=key, shape=np.shape(bad) if bad is not None else None):
                    check_bad(modified, cases.PARAMS)
        # Mixed precision between field and real materials must fail.
        if 'epsilon' in base:
            mixed = dict(base, epsilon=base['epsilon'].astype(np.float64))
            check_bad(mixed, cases.PARAMS)
            mixed = dict(base, sigma=base['sigma'].astype(np.float64))
            check_bad(mixed, cases.PARAMS)
        check_bad(dict(base, sigma_pml=base['sigma_pml'][0]), cases.PARAMS)
        check_bad(dict(base, kappa=base['kappa'][:1]), cases.PARAMS)
        with self.assertRaises(ValueError):
            f(**base, **cases.PARAMS, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**base, **cases.PARAMS, implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            f(**base, **cases.PARAMS, implementation='cuda_b256')
        with self.assertRaises(TypeError):
            f(**base, **cases.PARAMS, spacing=[1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'missing')
        with self.assertRaises(ValueError):
            f(**base, **cases.PARAMS, implementation=None)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_physical_checks_cuda(self):
        import cupy as cp
        stream = cp.cuda.Stream(non_blocking=True)
        default_call = get_operator(OP, 'cuda')
        explicit_call = get_operator(OP, 'cuda', 'cuda_b256')
        count = 0
        for case, expected in physical_checks():
            count += 1
            before = {k: v.tobytes() for k, v in case.arrays.items()}
            with stream:
                arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                for call in (default_call, explicit_call):
                    out = call(**arrays, **case.params)
                    self._assert_result(out, expected, arrays, cp)
            stream.synchronize()
            for key, value in case.arrays.items():
                self.assertEqual(value.tobytes(), before[key], 'host input modified: ' + key)
        self.assertGreater(count, 0)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_precisions_and_shapes(self):
        import cupy as cp
        stream = cp.cuda.Stream(non_blocking=True)
        shapes = list(cases.SMALL) + [(3, 1, 5), (5, 7, 1)] + list(cases.CASES)
        for dtype in cases.DTYPES:
            for index, shape in enumerate(shapes):
                case = cases.make(shape, dtype, 20261230 + index, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    snapshots = {k: v.copy() for k, v in arrays.items()} if shape in cases.SMALL else None
                    for call in (get_operator(OP, 'cuda'),
                                 get_operator(OP, 'cuda', 'cuda_b256')):
                        out = call(**arrays, **case.params)
                        self.assertIsInstance(out, cp.ndarray)
                        self._assert_result(out, expected, arrays, cp)
                    for key in arrays:
                        if snapshots is not None:
                            np.testing.assert_array_equal(arrays[key].get(), snapshots[key].get())
                stream.synchronize()

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        case = cases.make((3, 4, 5), 'complex64', 2027, cases.PARAMS)
        device = {k: cp.asarray(v) for k, v in case.arrays.items()}
        f = direct_call
        first = 'field' if 'field' in device else 'current'
        with self.assertRaises((TypeError, ValueError)):
            f(**device, **case.params, backend='numpy')
        bad = dict(device)
        bad[first] = device[first][..., ::-1]
        with self.assertRaises((TypeError, ValueError)):
            f(**bad, **case.params)
        bad = dict(device)
        bad[first] = device[first].astype(np.complex128)
        with self.assertRaises((TypeError, ValueError)):
            f(**bad, **case.params)
        bad_params = dict(case.params)
        bad_params['omega'] = 0.0
        with self.assertRaises((TypeError, ValueError)):
            f(**device, **bad_params)


if __name__ == '__main__':
    unittest.main()
