"""Independent oracle, physical identities and contract tests for fem.fem_global_assembly."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case

try:
    from . import case_fem_global_assembly as cases
except ImportError:
    import case_fem_global_assembly as cases

NAME = 'fem_global_assembly'
OP = 'fem.' + NAME
TOL = {'float32': 3e-5, 'float64': 2e-12}


def _assert_close(tc, actual, expected):
    tc.assertEqual(actual.shape, expected.shape)
    tc.assertEqual(actual.dtype, expected.dtype)
    tc.assertTrue(bool(np.isfinite(actual).all()))
    tol = TOL[np.dtype(expected.dtype).name]
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def cpu_reference(arrays, params):
    """Independent float64 accumulation into the supplied CSR slots, cast to input dtype."""
    local = arrays['local']
    dofs = arrays['dofs']
    row_ptr = arrays['row_ptr']
    col_idx = arrays['col_idx']
    dtype = local.dtype
    n = row_ptr.shape[0] - 1
    nnz = col_idx.shape[0]
    out = np.zeros(nnz, dtype=np.float64)
    if nnz == 0:
        return out.astype(dtype)
    lengths = row_ptr[1:] - row_ptr[:-1]
    row_of = np.repeat(np.arange(n, dtype=np.int64), lengths)
    csr_keys = row_of * np.int64(n) + col_idx
    for i in range(6):
        r = dofs[i].astype(np.int64, copy=False)
        for j in range(6):
            c = dofs[j]
            target = r * np.int64(n) + c
            pos = np.searchsorted(csr_keys, target, side='left')
            pos_safe = np.minimum(pos, nnz - 1)
            found = (pos < nnz) & (csr_keys[pos_safe] == target)
            vals = local[i, j].astype(np.float64, copy=False)[found]
            np.add.at(out, pos_safe[found], vals)
    return np.ascontiguousarray(out.astype(dtype), dtype=dtype)


def _case(name, arrays, dtype):
    dt = np.dtype(dtype)
    clean = {
        'local': np.ascontiguousarray(arrays['local'], dtype=dt),
        'dofs': np.ascontiguousarray(arrays['dofs'], dtype=np.int64),
        'row_ptr': np.ascontiguousarray(arrays['row_ptr'], dtype=np.int64),
        'col_idx': np.ascontiguousarray(arrays['col_idx'], dtype=np.int64),
    }
    return Case(name, clean, {})


def physical_checks():
    """Exact small CSR assembly identities for both supported precisions."""
    local1 = np.empty((6, 6, 1), dtype=np.float64)
    for i in range(6):
        for j in range(6):
            local1[i, j, 0] = 0.25 * (i + 1) - 0.5 * (j + 1) + (0.5 if i == j else 0.0)
    dofs1 = np.arange(6, dtype=np.int64).reshape(6, 1)
    row_ptr1 = np.arange(0, 37, 6, dtype=np.int64)
    col_idx1 = np.tile(np.arange(6, dtype=np.int64), 6)
    expected1 = local1[:, :, 0].reshape(-1)
    for dtype in ('float32', 'float64'):
        arrays = {'local': local1.astype(dtype), 'dofs': dofs1.copy(),
                  'row_ptr': row_ptr1.copy(), 'col_idx': col_idx1.copy()}
        yield _case('single-element-dense-' + dtype, arrays, dtype), expected1.astype(dtype)

    n = 9
    m = 3
    dofs = np.array([[0, 1, 0], [1, 2, 2], [2, 3, 4], [3, 4, 5],
                     [4, 5, 6], [5, 6, 7]], dtype=np.int64)
    lengths = np.array([9] * 8 + [0], dtype=np.int64)
    row_ptr = np.zeros(n + 1, dtype=np.int64)
    row_ptr[1:] = np.cumsum(lengths)
    col_idx = np.concatenate([np.arange(9, dtype=np.int64)] * 8)
    local = np.zeros((6, 6, m), dtype=np.float64)
    for k in range(m):
        for i in range(6):
            for j in range(6):
                local[i, j, k] = (0.3 * (i + 2) - 0.4 * (j + 1)) * (k + 1) - 0.35 * k
    dense = np.zeros((n, n), dtype=np.float64)
    for k in range(m):
        for i in range(6):
            for j in range(6):
                dense[dofs[i, k], dofs[j, k]] += local[i, j, k]
    expected = np.zeros(col_idx.shape[0], dtype=np.float64)
    for r in range(8):
        for c in range(9):
            expected[row_ptr[r] + c] = dense[r, c]
    for dtype in ('float32', 'float64'):
        arrays = {'local': local.astype(dtype), 'dofs': dofs.copy(),
                  'row_ptr': row_ptr.copy(), 'col_idx': col_idx.copy()}
        yield _case('shared-rows-extra-columns-and-empty-row-' + dtype,
                    arrays, dtype), expected.astype(dtype)

        zero_arrays = {
            'local': np.zeros((6, 6, 1), dtype=dtype),
            'dofs': np.arange(6, dtype=np.int64).reshape(6, 1),
            'row_ptr': np.zeros(7, dtype=np.int64),
            'col_idx': np.empty(0, dtype=np.int64),
        }
        yield (_case('empty-csr-pattern-' + dtype, zero_arrays, dtype),
               np.zeros(0, dtype=dtype))


def _bad_arrays(base):
    bad = []
    m = base['local'].shape[2]
    n = base['row_ptr'].shape[0] - 1
    nnz = base['col_idx'].shape[0]

    def put(key, value):
        d = dict(base)
        d[key] = value
        bad.append(d)

    put('local', base['local'].astype(np.int32))
    put('local', base['local'].astype(np.float16))
    put('local', base['local'].astype(np.complex64))
    put('dofs', base['dofs'].astype(np.int32))
    put('row_ptr', base['row_ptr'].astype(np.int32))
    put('col_idx', base['col_idx'].astype(np.int32))
    put('local', base['local'][:, :5, :])
    put('local', np.zeros((6, 6, 0), dtype=base['local'].dtype))
    put('dofs', base['dofs'][:5, :])
    put('dofs', base['dofs'][:, :-1])
    put('row_ptr', base['row_ptr'][:-1])
    put('row_ptr', base['row_ptr'].reshape(1, -1))
    put('col_idx', base['col_idx'].reshape(1, -1))
    put('local', base['local'][..., ::-1])
    put('dofs', base['dofs'][..., ::-1])
    put('row_ptr', base['row_ptr'][::-1])
    put('col_idx', base['col_idx'][::-1])

    nan_local = base['local'].copy()
    nan_local[0, 0, 0] = np.nan
    put('local', nan_local)
    inf_local = base['local'].copy()
    inf_local[1, 1, 0] = np.inf
    put('local', inf_local)

    d_hi = base['dofs'].copy()
    d_hi[0, 0] = n
    put('dofs', d_hi)
    d_neg = base['dofs'].copy()
    d_neg[0, 0] = -1
    put('dofs', d_neg)
    d_dup = base['dofs'].copy()
    d_dup[0, 0] = d_dup[1, 0]
    put('dofs', d_dup)

    rp0 = base['row_ptr'].copy()
    rp0[0] = 1
    put('row_ptr', rp0)
    rpend = base['row_ptr'].copy()
    rpend[-1] = nnz - 1
    put('row_ptr', rpend)
    rpdec = base['row_ptr'].copy()
    rpdec[2] = rpdec[3] + 5
    put('row_ptr', rpdec)

    c_rng = base['col_idx'].copy()
    c_rng[0] = n
    put('col_idx', c_rng)
    c_unsorted = base['col_idx'].copy()
    c_unsorted[:2] = c_unsorted[:2][::-1]
    put('col_idx', c_unsorted)
    return bad


def _cuda_bad_arrays(base):
    def put(key, value):
        d = dict(base)
        d[key] = value
        return d
    return [
        put('local', base['local'].astype(np.float16)),
        put('local', base['local'].astype(np.complex64)),
        put('dofs', base['dofs'].astype(np.int32)),
        put('row_ptr', base['row_ptr'].astype(np.int32)),
        put('col_idx', base['col_idx'].astype(np.int32)),
        put('local', base['local'][..., ::-1]),
        put('dofs', base['dofs'][..., ::-1]),
        put('col_idx', base['col_idx'][::-1]),
        put('local', base['local'][:, :5, :]),
        put('dofs', base['dofs'][:5, :]),
    ]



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
        from emkernels.ops.fem.fem_global_assembly import fem_global_assembly as module_fn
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
            cast = dict(arrays, local=arrays['local'].astype(np.float64 if arrays['local'].dtype == np.float32 else np.float32))
            _assert_close(self, fn(**cast, **base_params()), cpu_reference(cast, base_params()))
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
        from emkernels.ops.fem.fem_global_assembly import fem_global_assembly as module_fn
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
        cast = dict(dev, local=dev['local'].astype(np.float64 if dev['local'].dtype == np.float32 else np.float32))
        host_cast = {k:v.get() for k,v in cast.items()}
        _assert_close(self, fn(**cast, **base_params()).get(), cpu_reference(host_cast, base_params()))
        for index, bad in enumerate(_cuda_bad_arrays(dev)):
            with self.subTest(index=index):
                with self.assertRaises((TypeError, ValueError)):
                    fn(**bad, **base_params())
        with self.assertRaises(ValueError):
            fn(**dev, backend='numpy')
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_invalid_value_and_csr_inputs(self):
        import cupy as cp
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'cuda')
        base = cases.make((17,), 'float32', 778, cases.PARAMS).arrays
        n = base['row_ptr'].shape[0] - 1
        nnz = base['col_idx'].shape[0]
        bad_inputs = []
        for value in (np.nan, np.inf, -np.inf):
            arr = base['local'].copy()
            arr[0, 0, 0] = value
            bad_inputs.append({'local': arr})
        arr = base['dofs'].copy()
        arr[0, 0] = n
        bad_inputs.append({'dofs': arr})
        arr = base['dofs'].copy()
        arr[0, 0] = -1
        bad_inputs.append({'dofs': arr})
        arr = base['dofs'].copy()
        arr[0, 0] = arr[1, 0]
        bad_inputs.append({'dofs': arr})
        arr = base['row_ptr'].copy()
        arr[0] = 1
        bad_inputs.append({'row_ptr': arr})
        arr = base['row_ptr'].copy()
        arr[-1] = nnz - 1
        bad_inputs.append({'row_ptr': arr})
        arr = base['row_ptr'].copy()
        arr[2] = arr[3] + 1
        bad_inputs.append({'row_ptr': arr})
        arr = base['col_idx'].copy()
        arr[0] = n
        bad_inputs.append({'col_idx': arr})
        arr = base['col_idx'].copy()
        arr[0] = -1
        bad_inputs.append({'col_idx': arr})
        arr = base['col_idx'].copy()
        arr[1] = arr[0]
        bad_inputs.append({'col_idx': arr})
        arr = base['col_idx'].copy()
        arr[:2] = arr[:2][::-1]
        bad_inputs.append({'col_idx': arr})
        for index, changes in enumerate(bad_inputs):
            with self.subTest(index=index):
                bad = {key: cp.asarray(changes.get(key, value))
                       for key, value in base.items()}
                with self.assertRaises((TypeError, ValueError)):
                    fn(**bad, **base_params())

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_missing_pattern_entry_is_not_detected(self):
        import cupy as cp
        from emkernels.registry import get_operator
        fn = get_operator(OP, 'cuda')
        local = np.empty((6, 6, 1), dtype=np.float64)
        for i in range(6):
            for j in range(6):
                local[i, j, 0] = 10.0 * i + j
        row_ptr = np.array([0, 5, 11, 17, 23, 29, 35], dtype=np.int64)
        col_idx = np.concatenate([
            np.arange(0, 5, dtype=np.int64),
            np.tile(np.arange(6, dtype=np.int64), 5),
        ])
        arrays = {
            'local': local,
            'dofs': np.arange(6, dtype=np.int64).reshape(6, 1),
            'row_ptr': row_ptr,
            'col_idx': col_idx,
        }
        expected = cpu_reference(arrays, {})
        dev = {key: cp.asarray(value) for key, value in arrays.items()}
        out = fn(**dev, **base_params())
        _assert_close(self, out.get(), expected)


def base_params():
    return dict(cases.PARAMS)


if __name__ == '__main__':
    unittest.main()
