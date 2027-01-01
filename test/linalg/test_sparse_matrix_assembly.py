"""Independent vectorized reference and tests for sparse_matrix_assembly."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_operators
from emkernels.workloads import Case
from . import case_sparse_matrix_assembly as case_mod

OP = 'linalg.sparse_matrix_assembly'
SHAPE = (17,)


def cpu_reference(arrays, params):
    """lexsort-based stable COO->CSR oracle independent of candidate argsort."""
    rows = arrays['rows']
    cols = arrays['cols']
    values = arrays['values']
    n_rows = int(params['n_rows'])
    nnz = rows.shape[0]
    if nnz == 0:
        return (
            np.empty(0, dtype=values.dtype),
            np.empty(0, dtype=np.int64),
            np.zeros(n_rows + 1, dtype=np.int64),
        )
    original = np.arange(nnz, dtype=np.int64)
    order = np.lexsort((original, cols, rows))
    data = values[order].astype(values.dtype, copy=True)
    indices = cols[order].astype(np.int64, copy=True)
    counts = np.bincount(rows, minlength=n_rows).astype(np.int64, copy=False)
    indptr = np.empty(n_rows + 1, dtype=np.int64)
    indptr[0] = 0
    indptr[1:] = np.cumsum(counts, dtype=np.int64)
    return data, indices, indptr


def _case(shape, dtype, seed, params=None):
    p = dict(case_mod.PARAMS)
    if params:
        p.update(params)
    return case_mod.make(shape, dtype, seed, p)


def _manual(name, rows, cols, values, n_rows, n_cols):
    return Case(name, {
        'rows': np.ascontiguousarray(rows, dtype=np.int64),
        'cols': np.ascontiguousarray(cols, dtype=np.int64),
        'values': np.ascontiguousarray(values),
    }, {'n_rows': int(n_rows), 'n_cols': int(n_cols)})


def physical_checks():
    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        rows = np.array([1, 0, 1, 0], dtype=np.int64)
        cols = np.array([2, 0, 0, 2], dtype=np.int64)
        values = np.array([10, 1, 20, 2], dtype=dt)
        expected = (
            np.array([1, 2, 20, 10], dtype=dt),
            np.array([0, 2, 0, 2], dtype=np.int64),
            np.array([0, 2, 4], dtype=np.int64),
        )
        yield _manual('task-example', rows, cols, values, 2, 3), expected

    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        rows = np.array([0, 0, 1, 0], dtype=np.int64)
        cols = np.array([2, 2, 0, 2], dtype=np.int64)
        values = np.array([2, 3, 9, 4], dtype=dt)
        expected = (
            np.array([2, 3, 4, 9], dtype=dt),
            np.array([2, 2, 2, 0], dtype=np.int64),
            np.array([0, 3, 4], dtype=np.int64),
        )
        yield _manual('stable-duplicates', rows, cols, values, 2, 3), expected

    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        rows = np.empty(0, dtype=np.int64)
        cols = np.empty(0, dtype=np.int64)
        values = np.empty(0, dtype=dt)
        expected = (
            np.empty(0, dtype=dt),
            np.empty(0, dtype=np.int64),
            np.zeros(4, dtype=np.int64),
        )
        yield _manual('empty-nnz', rows, cols, values, 3, 4), expected

    dt = np.dtype('complex128')
    rows = np.array([0, 0, 2, 3, 3], dtype=np.int64)
    cols = np.array([1, 4, 0, 2, 2], dtype=np.int64)
    values = np.array([1, 2, 3, 4, 5], dtype=dt)
    expected = (
        values.copy(),
        cols.copy(),
        np.array([0, 2, 2, 3, 5], dtype=np.int64),
    )
    yield _manual('canonical-identity', rows, cols, values, 4, 5), expected


class SparseAssemblyTests(unittest.TestCase):
    def _check_invariants(self, case, out):
        data, indices, indptr = out
        rows = case.arrays['rows']
        cols = case.arrays['cols']
        values = case.arrays['values']
        n_rows = int(case.params['n_rows'])
        nnz = rows.shape[0]
        self.assertEqual(data.shape, (nnz,))
        self.assertEqual(indices.shape, (nnz,))
        self.assertEqual(indptr.shape, (n_rows + 1,))
        self.assertEqual(data.dtype, values.dtype)
        self.assertEqual(indices.dtype, np.dtype(np.int64))
        self.assertEqual(indptr.dtype, np.dtype(np.int64))
        self.assertEqual(int(indptr[0]), 0)
        self.assertEqual(int(indptr[-1]), nnz)
        self.assertTrue(bool(np.all(np.diff(indptr) >= 0)))
        counts = np.bincount(rows, minlength=n_rows).astype(np.int64)
        np.testing.assert_array_equal(np.diff(indptr), counts)
        if nnz > 1:
            breaks = np.zeros(nnz - 1, dtype=bool)
            starts = indptr[:-1]
            starts = starts[(starts > 0) & (starts < nnz)]
            breaks[starts - 1] = True
            valid = ~breaks
            self.assertTrue(bool(np.all(indices[:-1][valid] <= indices[1:][valid])))
        np.testing.assert_array_equal(np.sort(data), np.sort(values))
        np.testing.assert_array_equal(np.sort(indices), np.sort(cols))

    def _check_numpy_case(self, case, expected):
        before = {k: v.copy() for k, v in case.arrays.items()}
        for key in ('default', 'numpy_roll'):
            out = get_operator(OP, 'numpy', key)(**case.arrays, **case.params)
            self.assertIsInstance(out, tuple)
            self.assertEqual(len(out), 3)
            self._check_invariants(case, out)
            for arr, exp in zip(out, expected):
                self.assertIsInstance(arr, np.ndarray)
                self.assertEqual(arr.shape, exp.shape)
                self.assertEqual(arr.dtype, exp.dtype)
                self.assertTrue(arr.flags.c_contiguous)
                if arr.size:
                    self.assertFalse(any(np.shares_memory(arr, a)
                                         for a in case.arrays.values() if a.size))
                np.testing.assert_array_equal(arr, exp)
            for i in range(3):
                for j in range(i + 1, 3):
                    if out[i].size and out[j].size:
                        self.assertFalse(np.shares_memory(out[i], out[j]))
        for key in case.arrays:
            np.testing.assert_array_equal(case.arrays[key], before[key])

    def test_numpy(self):
        for dtype in case_mod.DTYPES:
            for shape in case_mod.SMALL:
                case = _case(shape, dtype, 719)
                self._check_numpy_case(case, cpu_reference(case.arrays, case.params))
            for shape in ((1, 1), (2, 3), (3, 2), (5, 7)):
                case = _case(shape, dtype, 720)
                self._check_numpy_case(case, cpu_reference(case.arrays, case.params))
            empty = _case((5,), dtype, 721, {'n_cols': 7, 'nnz': 0})
            self._check_numpy_case(empty, cpu_reference(empty.arrays, empty.params))

    def test_spmv_consistency(self):
        for dtype, tol in (('complex64', 3e-5), ('complex128', 2e-12)):
            case = _case((5, 9), dtype, 31, {'nnz': 23})
            data, indices, indptr = get_operator(OP, 'numpy')(
                **case.arrays, **case.params)
            rng = np.random.default_rng(32)
            dt = np.dtype(dtype)
            x = (rng.standard_normal(9) + 1j * rng.standard_normal(9)).astype(dt)
            rows = case.arrays['rows']
            cols = case.arrays['cols']
            values = case.arrays['values']
            direct = np.zeros(5, dtype=dt)
            np.add.at(direct, rows, values * x[cols])
            csr = np.zeros(5, dtype=dt)
            for r in range(5):
                lo, hi = int(indptr[r]), int(indptr[r + 1])
                csr[r] = np.sum(data[lo:hi] * x[indices[lo:hi]])
            np.testing.assert_allclose(csr, direct, rtol=tol, atol=tol)

    def test_real_shapes(self):
        for i, shape in enumerate(case_mod.CASES):
            seed = 20270181 + i
            for dtype in case_mod.DTYPES:
                case = case_mod.make(shape, dtype, seed, {})
                self._check_numpy_case(case, cpu_reference(case.arrays, case.params))

    def test_physical_checks(self):
        checks = list(physical_checks())
        self.assertTrue(checks)
        for case, expected in checks:
            self.assertIsInstance(case, Case)
            self.assertEqual(len(expected), 3)
            self._check_numpy_case(case, expected)

    def test_registry(self):
        self.assertIn(OP, list_operators('linalg'))
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'numpy_roll')

    def test_contract(self):
        case = _case((2, 3), 'complex64', 14)
        good = dict(case.arrays, **case.params)
        func = get_operator(OP, 'numpy')
        rows = good['rows']
        cols = good['cols']
        values = good['values']

        bad_rows = [rows.astype(np.int32), rows.reshape(1, -1), rows[:-1],
                    rows[::-1]]
        raw = np.empty(rows.nbytes + 1, dtype=np.uint8)
        bad_rows.append(raw[1:].view(rows.dtype).reshape(rows.shape))
        for bad in bad_rows:
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'rows': bad})

        bad_cols = [cols.astype(np.int32), cols.reshape(1, -1), cols[:-1],
                    cols[::-1]]
        rawc = np.empty(cols.nbytes + 1, dtype=np.uint8)
        bad_cols.append(rawc[1:].view(cols.dtype).reshape(cols.shape))
        for bad in bad_cols:
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'cols': bad})

        bad_values = [values.astype(np.float32), values.astype(np.int32),
                      values[:-1], values[::-1]]
        rawv = np.empty(values.nbytes + 1, dtype=np.uint8)
        bad_values.append(rawv[1:].view(values.dtype).reshape(values.shape))
        for bad in bad_values:
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'values': bad})

        for bad in (0, -1, True, 1.0, 2**63, '3'):
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'n_rows': bad})
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'n_cols': bad})
        with self.assertRaises(ValueError):
            func(**good, backend='cpu')
        with self.assertRaises(ValueError):
            func(**good, implementation='missing')
        with self.assertRaises(ValueError):
            func(**good, implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')

        empty = _case((5,), 'complex64', 15, {'n_cols': 7, 'nnz': 0})
        data, indices, indptr = get_operator(OP, 'numpy')(
            **empty.arrays, **empty.params)
        self.assertEqual((data.shape, indices.shape, indptr.shape),
                         ((0,), (0,), (6,)))
        self.assertEqual((data.dtype, indices.dtype, indptr.dtype),
                         (np.dtype('complex64'), np.dtype('int64'), np.dtype('int64')))
        np.testing.assert_array_equal(indptr, np.zeros(6, dtype=np.int64))
        self.assertFalse(any(np.shares_memory(data, a) for a in empty.arrays.values()
                             if a.size))
        larger = get_operator(OP, 'numpy')(**{**good, 'n_cols': 11})
        base = get_operator(OP, 'numpy')(**good)
        for a, b in zip(larger, base):
            np.testing.assert_array_equal(a, b)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
        import cupy as cp

        stream = cp.cuda.Stream(non_blocking=True)

        def check(case, expected):
            with stream:
                arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                snapshots = {k: v.copy() for k, v in arrays.items()}
                for key in ('default', 'cuda_b256'):
                    out = get_operator(OP, 'cuda', key)(**arrays, **case.params)
                    stream.synchronize()
                    self.assertIsInstance(out, tuple)
                    self.assertEqual(len(out), 3)
                    for arr, exp in zip(out, expected):
                        self.assertEqual(arr.shape, exp.shape)
                        self.assertEqual(arr.dtype, exp.dtype)
                        self.assertTrue(arr.flags.c_contiguous)
                        if arr.size:
                            self.assertFalse(any(cp.may_share_memory(arr, v)
                                                 for v in arrays.values() if v.size))
                        np.testing.assert_array_equal(arr.get(), exp)
                    for i in range(3):
                        for j in range(i + 1, 3):
                            if out[i].size and out[j].size:
                                self.assertFalse(cp.may_share_memory(out[i], out[j]))
                    for name in arrays:
                        np.testing.assert_array_equal(arrays[name].get(),
                                                      snapshots[name].get())

        for dtype in case_mod.DTYPES:
            for shape in case_mod.SMALL:
                case = _case(shape, dtype, 719)
                check(case, cpu_reference(case.arrays, case.params))
            for shape in ((1, 1), (2, 3), (3, 2), (5, 7)):
                case = _case(shape, dtype, 720)
                check(case, cpu_reference(case.arrays, case.params))
            empty = _case((5,), dtype, 721, {'n_cols': 7, 'nnz': 0})
            check(empty, cpu_reference(empty.arrays, empty.params))
            for i, shape in enumerate(case_mod.CASES):
                case = case_mod.make(shape, dtype, 20270181 + i, {})
                check(case, cpu_reference(case.arrays, case.params))
        for case, expected in physical_checks():
            check(case, expected)


if __name__ == '__main__':
    unittest.main()
