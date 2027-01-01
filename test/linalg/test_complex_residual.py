"""Independent vectorized CPU reference, physical checks and contract tests."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels import linalg, get_operator, list_implementations, list_operators
from . import case_complex_residual as cases

NAME = 'complex_residual'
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
    b = arrays['b']
    dtype = x.dtype
    high = np.complex128
    out = b.astype(high, copy=False).copy()
    d = data.astype(high, copy=False)
    if d.size:
        xv = x.astype(high, copy=False)
        lengths = np.diff(indptr)
        starts = indptr[:-1]
        nonempty = lengths > 0
        if np.any(nonempty):
            product = d * xv[indices]
            out[nonempty] -= np.add.reduceat(product, starts[nonempty])
    return out.astype(dtype, copy=False)


def physical_checks():
    for dtype in ('complex128', 'complex64'):
        arrays = dict(data=[2], indices=[0], indptr=[0, 1, 1],
                      x=[1 + 1j, -3], b=[1, 2j])
        yield _case('residual-example-' + dtype, arrays, dtype), np.asarray(
            [-1 - 2j, 2j], dtype=dtype)
    for dtype in ('complex128', 'complex64'):
        arrays = dict(data=[2], indices=[0], indptr=[0, 1],
                      x=[1 + 1j], b=[1])
        yield _case('residual-sign-' + dtype, arrays, dtype), np.asarray(
            [-1 - 2j], dtype=dtype)
    arrays = dict(data=[1 + 1j, 2j], indices=[1, 0], indptr=[0, 1, 2],
                  x=[0, 0], b=[3 - 1j, -2 + 4j])
    yield _case('residual-x0', arrays, 'complex128'), np.asarray(
        [3 - 1j, -2 + 4j], dtype=np.complex128)
    arrays = dict(data=[1 + 1j, 2j], indices=[1, 0], indptr=[0, 1, 2],
                  x=[2, -1j], b=[0, 0])
    yield _case('residual-b0', arrays, 'complex128'), np.asarray(
        [-1 + 1j, -4j], dtype=np.complex128)
    for dtype in ('complex128', 'complex64'):
        b = np.asarray([1 + 2j, -3j, 2], dtype=dtype)
        arrays = dict(data=np.empty(0, dtype=dtype),
                      indices=np.empty(0, dtype=np.int64),
                      indptr=np.zeros(4, dtype=np.int64),
                      x=np.ones(3, dtype=dtype), b=b)
        yield _case('residual-empty-' + dtype, arrays, dtype), b.copy()
    arrays = dict(data=[1, 1], indices=[0, 0], indptr=[0, 2],
                  x=[1 + 1j], b=[3])
    yield _case('residual-duplicate', arrays, 'complex128'), np.asarray(
        [1 - 2j], dtype=np.complex128)
    arrays = dict(data=[2, 3j], indices=[0, 1], indptr=[0, 1, 2],
                  x=[1 + 1j, -2], b=[2 + 2j, -6j])
    yield _case('residual-consistent', arrays, 'complex128'), np.zeros(
        2, dtype=np.complex128)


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
        (clone(indptr=base['indptr'][:-1]), {}),
        (clone(x=base['x'].astype(np.complex128)), {}),
        (clone(b=base['b'].astype(np.complex128)), {}),
        (clone(x=base['x'][:-1]), {}),
        (clone(b=base['b'][:-1]), {}),
        (clone(b=base['b'][::-1]), {}),
        (clone(x=base['x'].reshape(1, -1)), {}),
        (clone(b=base['b'].reshape(1, -1)), {}),
        (clone(data=base['data'][::-1]), {}),
        (dict(data=np.empty(0, dtype=base['data'].dtype),
              indices=np.empty(0, dtype=np.int64),
              indptr=np.array([0], dtype=np.int64),
              x=np.empty(0, dtype=base['x'].dtype),
              b=np.empty(0, dtype=base['b'].dtype)), {}),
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
            self.assertEqual(set(case.arrays), {'data', 'indices', 'indptr', 'x', 'b'})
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
                self.assertEqual(set(case.arrays), {'data', 'indices', 'indptr', 'x', 'b'})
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
