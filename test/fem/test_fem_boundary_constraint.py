"""Independent reference, physical checks and precision tests for fem_boundary_constraint."""
import json
import os
import unittest

import numpy as np
from emkernels.workloads import Case

from emkernels.test.fem import case_fem_boundary_constraint as cases

OP = 'fem.fem_boundary_constraint'
NAME = 'fem_boundary_constraint'
TOL = {np.dtype('float32'): 0.0, np.dtype('float64'): 0.0}


def cpu_reference(arrays, params):
    out = np.array(arrays['x'], dtype=arrays['x'].dtype, order='C', copy=True)
    dofs = arrays['constrained_dofs']
    if dofs.size:
        out[dofs] = arrays['values']
    return out


def _case(name, x, dofs, values, dtype):
    dt = np.dtype(dtype)
    arrays = {
        'x': np.ascontiguousarray(x, dtype=dt),
        'constrained_dofs': np.ascontiguousarray(dofs, dtype=np.int64),
        'values': np.ascontiguousarray(values, dtype=dt),
    }
    return Case(name, arrays, {})


def physical_checks():
    for dtype in ('float64', 'float32'):
        yield (_case('task-example-' + dtype, [1, 2, 3, 4], [1, 3], [0, -5], dtype),
               np.array([1, 0, 3, -5], dtype=dtype))
        x = np.array([2.5, -1.5, 3.25, 4.0, -0.75, 6.5, 7.0, -2.0,
                      1.25, 0.5, -3.0, 8.0, 0.125, -4.5, 5.5, 9.0], dtype=dtype)
        dofs = np.array([15, 0, 7, 3], dtype=np.int64)
        yield (_case('pec-zero-endpoints-shuffled-' + dtype, x, dofs, np.zeros(4), dtype),
               np.array([0.0, -1.5, 3.25, 0.0, -0.75, 6.5, 7.0, 0.0,
                         1.25, 0.5, -3.0, 8.0, 0.125, -4.5, 5.5, 0.0], dtype=dtype))
        yield (_case('empty-constraints-' + dtype, x, np.empty(0, dtype=np.int64),
                     np.empty(0, dtype=dtype), dtype), x.copy())
        perm = np.array([15, 0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8, 7], dtype=np.int64)
        vals = np.arange(16, dtype=dtype) * (-0.5)
        expected = np.empty(16, dtype=dtype)
        for pos, value in zip(perm.tolist(), vals.tolist()):
            expected[pos] = value
        yield _case('all-dofs-constrained-' + dtype, x, perm, vals, dtype), expected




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
        np.testing.assert_array_equal(actual, expected)

    def test_small_and_workload_shapes_numpy(self):
        from emkernels import fem
        from emkernels.registry import get_operator, list_implementations
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))
        calls = [get_operator(OP, 'numpy'), getattr(fem, NAME)]
        shapes = list(cases.SMALL) + [(2,), (17,)] + list(cases.CASES)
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

    def test_linear_combination_exactness_and_k_values(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy', implementation='numpy_roll')
        for n, k in ((1, 0), (1, 1), (16, 1), (16, 16), (19, 4)):
            rng = np.random.default_rng(77 + n + k)
            x = rng.standard_normal(n).astype(np.float64)
            dofs = rng.permutation(n)[:k].astype(np.int64)
            values = rng.standard_normal(k).astype(np.float64)
            arrays = {'x': x, 'constrained_dofs': dofs, 'values': values}
            out = call(**arrays)
            self._assert_match(out, cpu_reference(arrays, {}))

    def test_contract_numpy(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        case = cases.make((33,), 'float32', 14, cases.PARAMS)
        base = case.arrays
        dofs_dup = base['constrained_dofs'].copy()
        dofs_dup[1] = dofs_dup[0]
        dofs_neg = base['constrained_dofs'].copy()
        dofs_neg[0] = -1
        dofs_hi = base['constrained_dofs'].copy()
        dofs_hi[0] = base['x'].shape[0]
        vals_nan = base['values'].copy()
        vals_nan[0] = np.nan
        bad = [
            {**base, 'x': base['x'].astype(np.float64)},
            {**base, 'x': base['x'][::-1]},
            {**base, 'x': base['x'][None, :]},
            {**base, 'x': np.empty(0, dtype=np.float32)},
            {**base, 'constrained_dofs': base['constrained_dofs'].astype(np.int32)},
            {**base, 'constrained_dofs': dofs_dup},
            {**base, 'constrained_dofs': dofs_neg},
            {**base, 'constrained_dofs': dofs_hi},
            {**base, 'values': base['values'][:-1]},
            {**base, 'values': vals_nan},
            {**base, 'values': base['values'].astype(np.float64)},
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
        shapes = list(cases.SMALL) + [(2,), (17,), cases.CASES[0]]
        for dtype in cases.DTYPES:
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
                        self.assertEqual(out.dtype, arrays['x'].dtype)
                        np.testing.assert_array_equal(out.get(), expected)
                        for key, arr in arrays.items():
                            self.assertFalse(cp.may_share_memory(out, arr))
                stream.synchronize()
                for key, arr in arrays.items():
                    np.testing.assert_array_equal(arr.get(), before[key])
        case = cases.make((33,), 'float32', 14, cases.PARAMS)
        cu = {k: cp.asarray(v) for k, v in case.arrays.items()}
        with self.assertRaises((TypeError, ValueError)):
            call(**case.arrays)
        for bad_arr in (cu['x'].astype(cp.float64), cu['x'][::-1], cu['x'][None, :]):
            with self.assertRaises((TypeError, ValueError)):
                call(**{**cu, 'x': bad_arr})
        bad_dofs = cu['constrained_dofs'].copy()
        bad_dofs[1] = bad_dofs[0]
        with self.assertRaises((TypeError, ValueError)):
            call(**{**cu, 'constrained_dofs': bad_dofs})


if __name__ == '__main__':
    unittest.main()
