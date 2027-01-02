"""Independent oracle, physical identities and contract tests for fem.fem_matrix_free_apply."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case

try:
    from . import case_fem_matrix_free_apply as cases
except ImportError:
    import case_fem_matrix_free_apply as cases

NAME = 'fem_matrix_free_apply'
OP = 'fem.' + NAME
TOL = {'float32': 3e-5, 'float64': 2e-12}


def _assert_close(tc, actual, expected):
    tc.assertEqual(actual.shape, expected.shape)
    tc.assertEqual(actual.dtype, expected.dtype)
    tc.assertTrue(bool(np.isfinite(actual).all()))
    tol = TOL[np.dtype(expected.dtype).name]
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def cpu_reference(arrays, params):
    """Independent float64 scatter accumulation of K_n x_n, cast to input dtype."""
    local = arrays['local']
    dofs = arrays['dofs']
    x = arrays['x']
    dtype = local.dtype
    y = np.zeros(x.shape[0], dtype=np.float64)
    l64 = local.astype(np.float64, copy=False)
    x64 = x.astype(np.float64, copy=False)
    for i in range(6):
        gi = dofs[i]
        for j in range(6):
            gj = dofs[j]
            np.add.at(y, gi, l64[i, j] * x64[gj])
    return np.ascontiguousarray(y.astype(dtype), dtype=dtype)


def _case(name, arrays, dtype):
    dt = np.dtype(dtype)
    clean = {
        'local': np.ascontiguousarray(arrays['local'], dtype=dt),
        'dofs': np.ascontiguousarray(arrays['dofs'], dtype=np.int64),
        'x': np.ascontiguousarray(arrays['x'], dtype=dt),
    }
    return Case(name, clean, {})


def physical_checks():
    """Identity, shared-DOF accumulation, non-symmetry and untouched-DOF cases."""
    x6 = np.array([1.0, -2.0, 3.0, 4.5, -5.0, 6.0], dtype=np.float64)
    ident = np.eye(6, dtype=np.float64)[:, :, None]
    dofs1 = np.arange(6, dtype=np.int64).reshape(6, 1)
    for dtype in ('float32', 'float64'):
        arrays = {'local': ident.astype(dtype), 'dofs': dofs1.copy(),
                  'x': x6.astype(dtype)}
        yield _case('identity-single-element-' + dtype, arrays, dtype), x6.astype(dtype)

    m = 2
    dofs = np.array([[0, 5], [1, 1], [2, 2], [3, 3], [4, 4], [5, 6]], dtype=np.int64)
    for dtype in ('float32', 'float64'):
        arrays = {
            'local': np.broadcast_to(ident, (6, 6, m)).astype(dtype).copy(),
            'dofs': dofs.copy(),
            'x': np.array([1.0, 2.0, -1.0, 3.5, 0.5, 4.0, -2.5], dtype=dtype),
        }
        expected = np.array([1.0, 4.0, -2.0, 7.0, 1.0, 8.0, -2.5], dtype=dtype)
        yield _case('shared-dofs-two-elements-' + dtype, arrays, dtype), expected

    n = 8
    m = 3
    dofs = np.array([[0, 5, 0], [1, 1, 2], [2, 2, 3],
                     [3, 3, 4], [4, 4, 5], [5, 6, 6]], dtype=np.int64)
    local = np.zeros((6, 6, m), dtype=np.float64)
    for k in range(m):
        for i in range(6):
            for j in range(6):
                local[i, j, k] = (0.2 * (i + 1) - 0.15 * (j + 2)) * (k + 1)
    x = np.linspace(-1.0, 1.0, n)
    expected = np.zeros(n, dtype=np.float64)
    for k in range(m):
        for i in range(6):
            for j in range(6):
                expected[dofs[i, k]] += local[i, j, k] * x[dofs[j, k]]
    for dtype in ('float32', 'float64'):
        arrays = {'local': local.astype(dtype), 'dofs': dofs.copy(),
                  'x': x.astype(dtype)}
        yield _case('nonsymmetric-and-untouched-dofs-' + dtype,
                    arrays, dtype), expected.astype(dtype)


def _bad_arrays(base):
    bad = []
    other = np.float64 if base['local'].dtype == np.float32 else np.float32
    n = base['x'].shape[0]

    def put(key, value):
        d = dict(base)
        d[key] = value
        bad.append(d)

    put('local', base['local'].astype(np.int32))
    put('local', base['local'].astype(other))
    put('local', base['local'].astype(np.complex64))
    put('dofs', base['dofs'].astype(np.int32))
    put('x', base['x'].astype(other))
    put('local', base['local'][:, :5, :])
    put('local', np.zeros((6, 6, 0), dtype=base['local'].dtype))
    put('dofs', base['dofs'][:5, :])
    put('dofs', base['dofs'][:, :-1])
    put('x', base['x'][:-1])
    put('x', np.zeros((0,), dtype=base['x'].dtype))
    put('x', base['x'].reshape(1, -1))
    put('local', base['local'][..., ::-1])
    put('dofs', base['dofs'][..., ::-1])
    put('x', base['x'][::-1])

    nan_local = base['local'].copy()
    nan_local[0, 0, 0] = np.nan
    put('local', nan_local)
    nan_x = base['x'].copy()
    nan_x[0] = np.inf
    put('x', nan_x)
    d_hi = base['dofs'].copy()
    d_hi[0, 0] = n
    put('dofs', d_hi)
    d_neg = base['dofs'].copy()
    d_neg[0, 0] = -1
    put('dofs', d_neg)
    d_dup = base['dofs'].copy()
    d_dup[0, 0] = d_dup[1, 0]
    put('dofs', d_dup)
    return bad


def _cuda_bad_arrays(base):
    other = np.float64 if base['local'].dtype == np.float32 else np.float32
    def put(key, value):
        d = dict(base)
        d[key] = value
        return d
    return [
        put('local', base['local'].astype(other)),
        put('local', base['local'].astype(np.complex64)),
        put('dofs', base['dofs'].astype(np.int32)),
        put('x', base['x'].astype(other)),
        put('local', base['local'][..., ::-1]),
        put('dofs', base['dofs'][..., ::-1]),
        put('x', base['x'][::-1]),
        put('local', base['local'][:, :5, :]),
        put('dofs', base['dofs'][:5, :]),
        put('x', base['x'][:-1]),
    ]



def _cuda_value_errors(base):
    n = base['x'].shape[0]

    def put(key, value):
        d = dict(base)
        d[key] = value
        return d

    bad = []
    nan_local = base['local'].copy()
    nan_local[0, 0, 0] = np.nan
    bad.append(put('local', nan_local))
    inf_local = base['local'].copy()
    inf_local[1, 1, 0] = np.inf
    bad.append(put('local', inf_local))
    nan_x = base['x'].copy()
    nan_x[0] = np.nan
    bad.append(put('x', nan_x))
    inf_x = base['x'].copy()
    inf_x[0] = np.inf
    bad.append(put('x', inf_x))
    high = base['dofs'].copy()
    high[0, 0] = n
    bad.append(put('dofs', high))
    neg = base['dofs'].copy()
    neg[0, 0] = -1
    bad.append(put('dofs', neg))
    dup = base['dofs'].copy()
    dup[0, 0] = dup[1, 0]
    bad.append(put('dofs', dup))
    bad.append(put('local', base['local'][:, :, :0]))
    bad.append(put('x', base['x'][:0]))
    return bad


class OperatorTest(unittest.TestCase):
    def test_metadata(self):
        from emkernels.registry import list_implementations, list_operators
        self.assertIsInstance(cases.CASES, list)
        self.assertEqual(len(cases.CASES), 3)
        for shape in cases.CASES:
            self.assertIsInstance(shape, tuple)
        self.assertEqual(cases.DTYPES, ('float32', 'float64'))
        self.assertIsInstance(cases.PARAMS, dict)
        json.dumps(cases.PARAMS)
        self.assertIsInstance(cases.SMALL, list)
        self.assertEqual(len(cases.SMALL), 3)
        self.assertIn(OP, list_operators('fem'))
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))

    def test_physical_checks_numpy(self):
        from emkernels.registry import get_operator
        default_fn = get_operator(OP, 'numpy')
        explicit_fn = get_operator(OP, 'numpy', 'numpy_roll')
        count = 0
        for case, expected in physical_checks():
            count += 1
            before = {k: v.copy() for k, v in case.arrays.items()}
            with self.subTest(case=case.name):
                out = default_fn(**case.arrays, **case.params)
                _assert_close(self, out, expected)
                self.assertTrue(out.flags.c_contiguous)
                for key, value in case.arrays.items():
                    np.testing.assert_array_equal(value, before[key])
                    self.assertFalse(np.shares_memory(out, value))
                explicit = explicit_fn(**case.arrays, **case.params)
                _assert_close(self, explicit, expected)
                ref = cpu_reference(case.arrays, case.params)
                _assert_close(self, ref, expected)
                self.assertIsInstance(case, Case)
        self.assertGreater(count, 0)

    def test_numpy_reference_and_shapes(self):
        from emkernels.ops.fem.fem_matrix_free_apply import fem_matrix_free_apply as module_fn
        from emkernels.registry import get_operator
        default_fn = get_operator(OP, 'numpy')
        shapes = list(cases.SMALL) + list(cases.CASES)
        for dtype in cases.DTYPES:
            for index, shape in enumerate(shapes):
                case = cases.make(shape, dtype, 20261230 + index, cases.PARAMS)
                with self.subTest(shape=shape, dtype=dtype):
                    self.assertIsInstance(case, Case)
                    self.assertEqual(set(case.arrays), set(cases.KEYS))
                    before = {k: v.copy() for k, v in case.arrays.items()}
                    expected = cpu_reference(case.arrays, case.params)
                    out = default_fn(**case.arrays, **case.params)
                    direct = module_fn(**case.arrays, **case.params)
                    _assert_close(self, out, expected)
                    _assert_close(self, direct, expected)
                    self.assertTrue(out.flags.c_contiguous)
                    for key, value in case.arrays.items():
                        np.testing.assert_array_equal(value, before[key])
                        self.assertFalse(np.shares_memory(out, value))

    def test_numpy_contract(self):
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            arrays = cases.make((17,), dtype, 4321, cases.PARAMS).arrays
            for index, bad in enumerate(_bad_arrays(arrays)):
                with self.subTest(dtype=dtype, index=index):
                    with self.assertRaises((TypeError, ValueError)):
                        fn(**bad)
            valid = cases.make((7,), dtype, 4322, cases.PARAMS).arrays
            bad_list = dict(valid)
            bad_list['local'] = [1.0]
            with self.assertRaises((TypeError, ValueError)):
                fn(**bad_list)
            with self.assertRaises(ValueError):
                fn(**valid, backend='missing')
            with self.assertRaises(ValueError):
                fn(**valid, implementation='missing')
            with self.assertRaises(ValueError):
                fn(**valid, implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_physical_and_small(self):
        import cupy as cp
        from emkernels.ops.fem.fem_matrix_free_apply import fem_matrix_free_apply as module_fn
        from emkernels.registry import get_operator
        default_fn = get_operator(OP, 'cuda')
        explicit_fn = get_operator(OP, 'cuda', 'cuda_b256')
        stream = cp.cuda.Stream(non_blocking=True)
        for case, expected in physical_checks():
            host_arrays = case.arrays
            dev_arrays = {k: cp.asarray(v) for k, v in host_arrays.items()}
            with stream:
                out = default_fn(**dev_arrays, **case.params)
            stream.synchronize()
            with self.subTest(case=case.name):
                self.assertIsInstance(out, cp.ndarray)
                _assert_close(self, cp.asnumpy(out), expected)
                self.assertFalse(cp.may_share_memory(out, dev_arrays['local']))
        for dtype in cases.DTYPES:
            for index, shape in enumerate(cases.SMALL):
                case = cases.make(shape, dtype, 20262200 + index, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    outs = [
                        default_fn(**arrays, **case.params),
                        explicit_fn(**arrays, **case.params),
                        module_fn(**arrays, backend='cuda', implementation='cuda_b256'),
                    ]
                stream.synchronize()
                for out in outs:
                    with self.subTest(shape=shape, dtype=dtype):
                        _assert_close(self, cp.asnumpy(out), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_shapes_and_oracle_both_precisions(self):
        import cupy as cp
        from emkernels.registry import get_operator
        default_fn = get_operator(OP, 'cuda')
        explicit_fn = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in cases.DTYPES:
            for index, shape in enumerate(cases.CASES):
                case = cases.make(shape, dtype, 20263100 + index, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                dev_arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                before = {k: cp.asnumpy(v).copy() for k, v in dev_arrays.items()}
                out = default_fn(**dev_arrays, **case.params)
                explicit = explicit_fn(**dev_arrays, **case.params)
                cp.cuda.get_current_stream().synchronize()
                with self.subTest(shape=shape, dtype=dtype):
                    self.assertIsInstance(out, cp.ndarray)
                    self.assertEqual(out.dtype, cp.dtype(dtype))
                    self.assertEqual(out.shape, expected.shape)
                    _assert_close(self, cp.asnumpy(out), expected)
                    _assert_close(self, cp.asnumpy(explicit), expected)
                    for key, value in dev_arrays.items():
                        np.testing.assert_array_equal(cp.asnumpy(value), before[key])
                        self.assertFalse(cp.may_share_memory(out, value))
                    self.assertFalse(cp.may_share_memory(out, explicit))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_structural_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'cuda')
        base = cases.make((17,), 'float32', 777, cases.PARAMS).arrays
        dev = {k: cp.asarray(v) for k, v in base.items()}
        for index, bad in enumerate(_cuda_bad_arrays(dev)):
            with self.subTest(index=index):
                with self.assertRaises((TypeError, ValueError)):
                    fn(**bad, **base_params())
        with self.assertRaises(ValueError):
            fn(**dev, backend='numpy')
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'missing')


    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_value_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'cuda')
        for dtype in cases.DTYPES:
            base = cases.make((17,), dtype, 778, cases.PARAMS).arrays
            dev = {k: cp.asarray(v) for k, v in base.items()}
            for index, bad in enumerate(_cuda_value_errors(base)):
                arrays = {k: cp.asarray(v) for k, v in bad.items()}
                with self.subTest(dtype=dtype, index=index):
                    with self.assertRaises((TypeError, ValueError)):
                        fn(**arrays, **base_params())
            with self.assertRaises((TypeError, ValueError)):
                fn(**dict(dev, local=[1.0]), **base_params())


def base_params():
    return dict(cases.PARAMS)


if __name__ == '__main__':
    unittest.main()
