"""Independent vectorized CPU reference, physical checks and contract tests."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels import linalg, get_operator, list_implementations, list_operators
from . import case_complex_csr_spmv as cases

NAME = 'complex_csr_spmv'
OP = 'linalg.' + NAME
TOL = {np.dtype('complex64'): 3e-5, np.dtype('complex128'): 2e-12}


def _case(name, arrays, dtype):
    target = np.dtype(dtype)
    clean = {}
    for key, value in arrays.items():
        if key in ('indices', 'indptr'):
            clean[key] = np.ascontiguousarray(value, dtype=np.int64)
        elif key in ('data', 'x', 'b', 'B'):
            clean[key] = np.ascontiguousarray(value, dtype=target)
        else:
            clean[key] = value
    return Case(name, clean, {})


def _valid():
    return cases.make((5,), 'complex64', 321, cases.PARAMS).arrays


def cpu_reference(arrays, params):
    data = arrays['data']
    indices = arrays['indices']
    indptr = arrays['indptr']
    x = arrays['x']
    dtype = x.dtype
    high = np.complex128
    d = data.astype(high, copy=False)
    xv = x.astype(high, copy=False)
    out = np.zeros(x.shape[0], dtype=high)
    if d.size:
        lengths = np.diff(indptr)
        starts = indptr[:-1]
        nonempty = lengths > 0
        if np.any(nonempty):
            product = d * xv[indices]
            out[nonempty] = np.add.reduceat(product, starts[nonempty])
    return out.astype(dtype, copy=False)


def physical_checks():
    for dtype in ('complex128', 'complex64'):
        arrays = dict(data=[1 + 2j, -1j, 3], indices=[2, 0, 1],
                      indptr=[0, 2, 3, 3], x=[1, 2j, -1])
        yield _case('spmv-example-' + dtype, arrays, dtype), np.asarray(
            [-1 - 3j, 6j, 0], dtype=dtype)
    for dtype in ('complex128', 'complex64'):
        n = 5
        x = np.asarray([1 + 1j, -2j, 3, -4 + 0.5j, 2 - 3j], dtype=dtype)
        arrays = dict(data=np.ones(n, dtype=dtype), indices=np.arange(n),
                      indptr=np.arange(n + 1), x=x)
        yield _case('spmv-identity-' + dtype, arrays, dtype), x.copy()
    arrays = dict(data=[1 + 1j, 2 - 1j, 4], indices=[1, 1, 2],
                  indptr=[0, 2, 2, 3], x=[2, 3j, -1 + 1j])
    yield _case('spmv-duplicate-empty', arrays, 'complex128'), np.asarray(
        [9j, 0, -4 + 4j], dtype=np.complex128)
    for dtype in ('complex128', 'complex64'):
        n = 4
        arrays = dict(data=np.empty(0, dtype=dtype),
                      indices=np.empty(0, dtype=np.int64),
                      indptr=np.zeros(n + 1, dtype=np.int64),
                      x=np.ones(n, dtype=dtype))
        yield _case('spmv-nnz0-' + dtype, arrays, dtype), np.zeros(n, dtype=dtype)
    n = 7
    x = np.arange(n, dtype=np.complex128) + 1j * np.arange(n, 0, -1)
    indices = np.roll(np.arange(n), -1)
    arrays = dict(data=np.ones(n, dtype=np.complex128), indices=indices,
                  indptr=np.arange(n + 1), x=x)
    yield _case('spmv-permutation', arrays, 'complex128'), np.roll(x, -1).copy()


def _bad_inputs(base):
    def clone(**changes):
        arrays = {k: np.array(v, copy=True) for k, v in base.items()}
        arrays.update(changes)
        return arrays
    return [
        (clone(data=base['data'].astype(np.float32)), {}),
        (clone(data=base['data'].astype(np.complex128)), {}),
        (clone(indices=base['indices'].astype(np.int32)), {}),
        (clone(indices=base['indices'][:-1]), {}),
        (clone(indices=base['indices'].reshape(1, -1)), {}),
        (clone(indptr=base['indptr'][:-1]), {}),
        (clone(x=base['x'].astype(np.complex128)), {}),
        (clone(x=base['x'][:-1]), {}),
        (clone(x=base['x'].reshape(1, -1)), {}),
        (clone(x=base['x'][::-1]), {}),
        (clone(data=base['data'][::-1]), {}),
        (clone(indptr=base['indptr'], x=np.empty(0, dtype=base['x'].dtype)), {}),
        (dict(data=np.empty(0, dtype=base['data'].dtype),
              indices=np.empty(0, dtype=np.int64),
              indptr=np.array([0], dtype=np.int64),
              x=np.empty(0, dtype=base['x'].dtype)), {}),
        (clone(), {'implementation': 'not_an_implementation'}),
    ]


def _tolerance(dtype):
    return TOL[np.dtype(dtype)]


class OperatorTests(unittest.TestCase):
    def _assert_result(self, out, expected, inputs):
        self.assertEqual(out.shape, expected.shape)
        self.assertEqual(out.dtype, expected.dtype)
        self.assertTrue(np.isfinite(out).all())
        tol = _tolerance(expected.dtype)
        np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
        for value in inputs.values():
            self.assertFalse(np.shares_memory(out, value))

    def _assert_csr(self, arrays, dtype):
        data = arrays['data']
        indices = arrays['indices']
        indptr = arrays['indptr']
        self.assertEqual(data.dtype, np.dtype(dtype))
        self.assertEqual(indices.dtype, np.dtype('int64'))
        self.assertEqual(indptr.dtype, np.dtype('int64'))
        self.assertEqual(data.ndim, 1)
        self.assertEqual(indices.ndim, 1)
        self.assertEqual(indptr.ndim, 1)
        for key in ('data', 'indices', 'indptr'):
            self.assertTrue(arrays[key].flags.c_contiguous)
        self.assertTrue(np.isfinite(data).all())
        self.assertEqual(indices.shape, data.shape)
        self.assertGreaterEqual(indptr.shape[0], 2)
        self.assertEqual(int(indptr[0]), 0)
        self.assertEqual(int(indptr[-1]), data.shape[0])
        self.assertTrue(np.all(np.diff(indptr) >= 0))
        n = indptr.shape[0] - 1
        if indices.size:
            self.assertGreaterEqual(int(indices.min()), 0)
            self.assertLess(int(indices.max()), n)
        for key in ('x', 'b', 'B'):
            if key in arrays:
                self.assertEqual(arrays[key].dtype, data.dtype)
                self.assertTrue(arrays[key].flags.c_contiguous)
                self.assertTrue(np.isfinite(arrays[key]).all())

    def test_case_metadata(self):
        self.assertEqual(len(cases.CASES), 3)
        self.assertEqual(len(cases.SMALL), 3)
        self.assertEqual(cases.DTYPES, ('complex64', 'complex128'))
        self.assertIsInstance(cases.PARAMS, dict)
        json.dumps(cases.PARAMS)
        self.assertIn(OP, list_operators('linalg'))
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))

    def test_physical_checks(self):
        count = 0
        for case, expected in physical_checks():
            count += 1
            self.assertEqual(set(case.arrays), {'data', 'indices', 'indptr', 'x'})
            result = get_operator(OP, 'numpy')(**case.arrays, **case.params)
            self._assert_result(result, expected, case.arrays)
            reference = cpu_reference(case.arrays, case.params)
            self._assert_result(reference, expected, {})
        self.assertGreater(count, 0)

    def test_real_shapes_numpy(self):
        shapes = list(cases.SMALL) + [cases.CASES[0]]
        for index, shape in enumerate(shapes):
            for dtype in cases.DTYPES:
                case = cases.make(shape, dtype, 20270101 + index, cases.PARAMS)
                self.assertIsInstance(case, Case)
                self.assertEqual(set(case.arrays), {'data', 'indices', 'indptr', 'x'})
                for key in ('x', 'b', 'B'):
                    if key in case.arrays:
                        self.assertEqual(case.arrays[key].shape, tuple(shape))
                self._assert_csr(case.arrays, dtype)
                expected = cpu_reference(case.arrays, case.params)
                self.assertTrue(np.isfinite(expected).all())
                for call in (get_operator(OP, 'numpy'), getattr(linalg, NAME)):
                    before = {k: v.copy() for k, v in case.arrays.items()}
                    out = call(**case.arrays, **case.params)
                    self._assert_result(out, expected, case.arrays)
                    for key, value in before.items():
                        np.testing.assert_array_equal(case.arrays[key], value)

    def test_contract_numpy(self):
        base = _valid()
        out = getattr(linalg, NAME)(**base)
        self.assertIsInstance(out, np.ndarray)
        for arrays, kwargs in _bad_inputs(base):
            with self.assertRaises((TypeError, ValueError)):
                getattr(linalg, NAME)(**arrays, **kwargs)
        with self.assertRaises((TypeError, ValueError)):
            getattr(linalg, NAME)(**base, backend='missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract_and_shapes(self):
        import cupy as cp
        stream = cp.cuda.Stream(non_blocking=True)
        for index, shape in enumerate(cases.SMALL):
            for dtype in cases.DTYPES:
                case = cases.make(shape, dtype, 20270201 + index, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    outputs = [
                        get_operator(OP, 'cuda')(**arrays, **case.params),
                        getattr(linalg, NAME)(**arrays, **case.params),
                        getattr(linalg, NAME)(**arrays, **case.params,
                                              backend='cuda',
                                              implementation='cuda_b256'),
                    ]
                    for out in outputs:
                        self.assertIsInstance(out, cp.ndarray)
                        self.assertEqual(out.dtype, cp.dtype(dtype))
                        self.assertEqual(out.shape, expected.shape)
                        for value in arrays.values():
                            self.assertFalse(cp.may_share_memory(out, value))
                        tol = _tolerance(expected.dtype)
                        np.testing.assert_allclose(out.get(), expected,
                                                   rtol=tol, atol=tol)
                    for key, value in arrays.items():
                        np.testing.assert_array_equal(value.get(), before[key])
        base = _valid()
        cuda_base = {k: cp.asarray(v) for k, v in base.items()}
        with self.assertRaises((TypeError, ValueError)):
            getattr(linalg, NAME)(**cuda_base, backend='numpy',
                                  implementation='numpy_roll')
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'missing')


if __name__ == '__main__':
    unittest.main()
