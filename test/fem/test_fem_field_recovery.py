"""Independent reference, physical checks and precision tests for fem_field_recovery."""
import json
import os
import unittest

import numpy as np
from emkernels.workloads import Case

from emkernels.test.fem import case_fem_field_recovery as cases

OP = 'fem.fem_field_recovery'
NAME = 'fem_field_recovery'
TOL = {np.dtype('float32'): 3e-5, np.dtype('float64'): 2e-12}
_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64)
_GRAD = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def cpu_reference(arrays, params):
    a = arrays['a']
    dofs = arrays['dofs']
    jac = arrays['jacobian']
    m = dofs.shape[1]
    lam = np.full(4, 0.25, dtype=np.float64)
    what = np.empty((6, 3), dtype=np.float64)
    for e in range(6):
        u, v = int(_EDGES[e, 0]), int(_EDGES[e, 1])
        what[e] = lam[u] * _GRAD[v] - lam[v] * _GRAD[u]
    coeff = a.astype(np.float64, copy=False)[dofs]
    ref_field = np.einsum('ei,em->im', what, coeff)
    jmat = jac.astype(np.float64, copy=False).transpose(2, 0, 1)
    jinv_t = np.linalg.inv(jmat).transpose(0, 2, 1)
    out = np.einsum('mij,jm->im', jinv_t, ref_field)
    return np.ascontiguousarray(out, dtype=a.dtype)


def _constant_field_case(name, jacobian, c, dtype):
    dt = np.dtype(dtype)
    j = np.asarray(jacobian, dtype=np.float64)
    m = j.shape[2]
    p0 = np.array([0.3, -0.4, 0.2], dtype=np.float64)[:, None]
    p = np.empty((4, 3, m), dtype=np.float64)
    p[0] = p0
    for a in range(3):
        p[a + 1] = p0 + j[:, a, :]
    vals = np.empty((6, m), dtype=np.float64)
    for e in range(6):
        u, v = int(_EDGES[e, 0]), int(_EDGES[e, 1])
        dvec = p[v] - p[u]
        vals[e] = np.einsum('i,im->m', np.asarray(c, dtype=np.float64), dvec)
    dofs = (6 * np.arange(m, dtype=np.int64)[None, :]
            + np.arange(6, dtype=np.int64)[:, None])
    a = np.zeros(6 * m, dtype=dt)
    a[dofs.reshape(-1)] = vals.astype(dt).reshape(-1)
    arrays = {
        'a': np.ascontiguousarray(a, dtype=dt),
        'dofs': np.ascontiguousarray(dofs, dtype=np.int64),
        'jacobian': np.ascontiguousarray(j, dtype=dt),
    }
    expected = np.repeat(np.asarray(c, dtype=dt)[:, None], m, axis=1)
    return Case(name, arrays, {}), expected


def physical_checks():
    unit = np.eye(3, dtype=np.float64)[:, :, None]
    for dtype in ('float64', 'float32'):
        yield _constant_field_case('unit-tet-constant-123-' + dtype, unit, (1.0, 2.0, 3.0), dtype)
    theta = 0.41
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    shear_scale = np.array([[1.5, 0.3, -0.1], [0.0, 0.8, 0.2], [0.0, 0.0, 1.2]])
    j_aniso = np.matmul(rot, shear_scale)[:, :, None]
    for dtype in ('float64', 'float32'):
        yield _constant_field_case('shear-rotate-constant-' + dtype, j_aniso,
                                   (0.5, -1.25, 2.0), dtype)
        base = cases.make((9,), dtype, 501, cases.PARAMS)
        arrays = {k: v.copy() for k, v in base.arrays.items()}
        arrays['a'] = np.zeros_like(arrays['a'])
        yield Case('zero-dofs-zero-field-' + dtype, arrays, {}), np.zeros((3, 9), dtype=dt_of(dtype))


def dt_of(dtype):
    return np.dtype(dtype)




class _BackendMixin:
    def _assert_match(self, actual, expected):
        raise NotImplementedError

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

    def test_case_metadata(self):
        self.assertEqual(len(cases.CASES), 3)
        self.assertEqual(len(cases.SMALL), 3)
        self.assertIsInstance(cases.PARAMS, dict)
        json.dumps(cases.PARAMS)

    def test_physical_checks_numpy(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        count = 0
        for case, expected in physical_checks():
            count += 1
            out = call(**case.arrays, **case.params)
            self._assert_match(out, expected)
            ref = cpu_reference(case.arrays, case.params)
            self.assertEqual(ref.shape, expected.shape)
            self.assertEqual(ref.dtype, expected.dtype)
            self._assert_match(ref, expected)
        self.assertGreater(count, 0)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_physical_checks_cuda(self):
        import cupy as cp
        from emkernels.registry import get_operator
        call = get_operator(OP, 'cuda')
        for case, expected in physical_checks():
            arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
            before = {k: v.copy() for k, v in case.arrays.items()}
            out = call(**arrays, **case.params)
            self.assertEqual(out.shape, expected.shape)
            self.assertEqual(out.dtype, expected.dtype)
            self._assert_match(out.get(), expected)
            for key, value in case.arrays.items():
                np.testing.assert_array_equal(arrays[key].get(), before[key])


class OperatorTest(_BackendMixin, unittest.TestCase):
    def _assert_match(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(np.isfinite(actual).all())
        tol = TOL[np.dtype(expected.dtype)]
        np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)

    def test_small_and_workload_shapes_numpy(self):
        from emkernels import fem
        from emkernels.registry import get_operator, list_implementations
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))
        calls = [get_operator(OP, 'numpy'), getattr(fem, NAME)]
        shapes = list(cases.SMALL) + [(2,), (13,)] + list(cases.CASES)
        for dtype in cases.DTYPES:
            for index, shape in enumerate(shapes):
                case = cases.make(shape, dtype, 20270101 + index, cases.PARAMS)
                self.assertIsInstance(case, Case)
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                for call in calls:
                    out = call(**case.arrays, **case.params)
                    self.assertIsInstance(out, np.ndarray)
                    self._assert_match(out, expected)
                    for key, arr in case.arrays.items():
                        np.testing.assert_array_equal(arr, before[key])
                        self.assertFalse(np.shares_memory(out, arr))

    def test_linearity_and_mixed_dof_numbering(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        m = 11
        n = 6 * m
        jac = cases.make((m,), 'float64', 77, cases.PARAMS).arrays['jacobian']
        dofs = np.ascontiguousarray(6 * np.arange(m)[None, :] + np.arange(6)[:, None],
                                   dtype=np.int64)
        rng = np.random.default_rng(99)
        a_full1 = rng.standard_normal(n).astype(np.float64)
        a_full2 = rng.standard_normal(n).astype(np.float64)
        e1 = call(a_full1, dofs, jac)
        e2 = call(a_full2, dofs, jac)
        e_combo = call(0.5 * a_full1 - 1.25 * a_full2, dofs, jac)
        np.testing.assert_allclose(e_combo, 0.5 * e1 - 1.25 * e2, rtol=2e-12, atol=2e-12)
        self.assertFalse(np.shares_memory(e_combo, a_full1))

    def test_contract_numpy(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        case = cases.make((7,), 'float32', 14, cases.PARAMS)
        base = case.arrays
        dup = base['dofs'].copy()
        dup[1, 2] = dup[0, 2]
        oob = base['dofs'].copy()
        oob[0, 0] = base['a'].shape[0]
        neg = base['dofs'].copy()
        neg[0, 0] = -1
        j_neg = np.zeros_like(base['jacobian'])
        j_neg[1, 1] = 1.0
        j_neg[2, 2] = 1.0
        j_neg[0, 0] = -1.0
        j_zero = np.zeros_like(base['jacobian'])
        j_nan = base['jacobian'].copy()
        j_nan[0, 0, 0] = np.nan
        bad = [
            {**base, 'a': base['a'].astype(np.int32)},
            {**base, 'a': np.empty(0, dtype=np.float32)},
            {**base, 'dofs': base['dofs'].astype(np.int32)},
            {**base, 'dofs': base['dofs'][:5]},
            {**base, 'dofs': dup},
            {**base, 'dofs': oob},
            {**base, 'dofs': neg},
            {**base, 'jacobian': base['jacobian'].astype(np.float64)},
            {**base, 'jacobian': np.asfortranarray(base['jacobian'])},
            {**base, 'jacobian': j_neg},
            {**base, 'jacobian': j_zero},
            {**base, 'jacobian': j_nan},
        ]
        for arrays in bad:
            with self.assertRaises((TypeError, ValueError)):
                call(**arrays)
        with self.assertRaises((TypeError, ValueError)):
            call(**base, backend='missing')
        with self.assertRaises((TypeError, ValueError)):
            call(**base, implementation='missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_precisions_and_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        call = get_operator(OP, 'cuda')
        shapes = list(cases.SMALL) + [(2,), (13,), cases.CASES[0]]
        for dtype in cases.DTYPES:
            tol = TOL[np.dtype(dtype)]
            for index, shape in enumerate(shapes):
                case = cases.make(shape, dtype, 20270201 + index, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    for impl in ('default', 'cuda_b256'):
                        out = get_operator(OP, 'cuda', impl)(**arrays, **case.params)
                        self.assertIsInstance(out, cp.ndarray)
                        self.assertEqual(out.shape, expected.shape)
                        self.assertEqual(out.dtype, cp.dtype(dtype))
                        self.assertEqual(out.dtype, arrays['a'].dtype)
                        np.testing.assert_allclose(out.get(), expected, rtol=tol, atol=tol)
                        for key, arr in arrays.items():
                            self.assertFalse(cp.may_share_memory(out, arr))
                stream.synchronize()
                for key, arr in arrays.items():
                    np.testing.assert_array_equal(arr.get(), before[key])
        case = cases.make((7,), 'float32', 14, cases.PARAMS)
        cu = {k: cp.asarray(v) for k, v in case.arrays.items()}
        with self.assertRaises((TypeError, ValueError)):
            call(**case.arrays)
        for bad_arr in (cu['a'].astype(cp.float64), cu['a'][::-1], cu['a'][:0]):
            with self.assertRaises((TypeError, ValueError)):
                call(**{**cu, 'a': bad_arr})
        with self.assertRaises((TypeError, ValueError)):
            call(**{**cu, 'jacobian': cu['jacobian'][:, :, ::-1]})

    def _check_invalid_domain(self, call, xp):
        host = cases.make((7,), 'float32', 15, cases.PARAMS).arrays
        n = host['a'].shape[0]

        def dev(arrays):
            return {key: xp.asarray(np.ascontiguousarray(value))
                    for key, value in arrays.items()}

        def copy_host():
            return {key: value.copy() for key, value in host.items()}

        bad_inputs = []
        item = copy_host()
        item['a'][0] = np.nan
        bad_inputs.append(item)
        item = copy_host()
        item['a'][1] = np.inf
        bad_inputs.append(item)
        item = copy_host()
        item['jacobian'][0, 0, 0] = np.nan
        bad_inputs.append(item)
        item = copy_host()
        item['jacobian'][1, 1, 0] = np.inf
        bad_inputs.append(item)
        item = copy_host()
        item['dofs'][0, 0] = n
        bad_inputs.append(item)
        item = copy_host()
        item['dofs'][0, 0] = -1
        bad_inputs.append(item)
        item = copy_host()
        item['dofs'][1, 2] = item['dofs'][0, 2]
        bad_inputs.append(item)
        item = copy_host()
        item['jacobian'] = np.zeros_like(host['jacobian'])
        bad_inputs.append(item)
        item = copy_host()
        item['jacobian'] = np.zeros_like(host['jacobian'])
        item['jacobian'][0, 0, :] = -1.0
        item['jacobian'][1, 1, :] = 1.0
        item['jacobian'][2, 2, :] = 1.0
        bad_inputs.append(item)
        item = copy_host()
        item['jacobian'] = np.zeros_like(host['jacobian'])
        for axis in range(3):
            item['jacobian'][axis, axis, :] = np.float32(1e-20)
        bad_inputs.append(item)
        item = copy_host()
        item['jacobian'] = np.zeros_like(host['jacobian'])
        for axis in range(3):
            item['jacobian'][axis, axis, :] = np.float32(1e-13)
        bad_inputs.append(item)
        item = copy_host()
        item['a'] = host['a'].astype(np.int32)
        bad_inputs.append(item)
        item = copy_host()
        item['jacobian'] = host['jacobian'].astype(np.float64)
        bad_inputs.append(item)
        item = copy_host()
        item['dofs'] = host['dofs'].astype(np.int32)
        bad_inputs.append(item)

        for index, arrays in enumerate(bad_inputs):
            with self.subTest(index=index):
                with self.assertRaises((TypeError, ValueError)):
                    call(**dev(arrays))

        small = copy_host()
        small['jacobian'] = np.zeros_like(host['jacobian'])
        for axis in range(3):
            small['jacobian'][axis, axis, :] = np.float32(1e-6)
        out = call(**dev(small))
        actual = out if xp is np else out.get()
        self._assert_match(actual, cpu_reference(small, cases.PARAMS))

    def test_invalid_inputs_and_precision_guard_numpy(self):
        from emkernels.registry import get_operator
        self._check_invalid_domain(get_operator(OP, 'numpy'), np)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_invalid_inputs_and_precision_guard_cuda(self):
        import cupy as cp
        from emkernels.registry import get_operator
        self._check_invalid_domain(get_operator(OP, 'cuda'), cp)


if __name__ == '__main__':
    unittest.main()
