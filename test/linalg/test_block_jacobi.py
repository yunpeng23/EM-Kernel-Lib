"""Independent double precision reference and tests for block Jacobi."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_operators
from emkernels.workloads import Case
from . import case_block_jacobi as case_mod

OP = 'linalg.block_jacobi'
SHAPE = (1, 2)


def cpu_reference(arrays, params):
    """Vectorized complex128 oracle, returned at the input precision."""
    g = arrays['inv_blocks']
    x = arrays['x']
    nb, B, _ = g.shape
    gh = np.asarray(g, dtype=np.complex128)
    xh = np.asarray(x, dtype=np.complex128)
    y = np.sum(gh * xh.reshape(nb, 1, B), axis=2)
    return y.reshape(-1).astype(x.dtype, copy=True)


def _case(shape, dtype, seed):
    return case_mod.make(shape, np.dtype(dtype).name, seed, {})


def _manual(name, g, x):
    return Case(name, {
        'inv_blocks': np.ascontiguousarray(g),
        'x': np.ascontiguousarray(x),
    }, {})


def physical_checks():
    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        g = np.array([[[1 + 0j, 0 + 1j], [0 + 0j, 1 + 0j]]], dtype=dt)
        x = np.array([1 + 0j, 0 + 1j], dtype=dt)
        expected = np.array([0 + 0j, 0 + 1j], dtype=dt)
        yield _manual('non-conjugate-example', g, x), expected

    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        nb, B = 3, 4
        g = np.zeros((nb, B, B), dtype=dt)
        for b in range(nb):
            g[b] = np.eye(B, dtype=dt)
        x = (np.arange(nb * B) + 1j * np.arange(nb * B)[::-1]).astype(dt)
        yield _manual('identity-blocks', g, x), x.copy()

    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        d = np.array([1 + 2j, -3 + 0.5j, 2 - 1j, 0 + 4j, -1 - 2j], dtype=dt)
        x = (np.arange(5) + 1j * (5 - np.arange(5))).astype(dt)
        expected = (d * x).astype(dt)
        yield _manual('block-size-one', d.reshape(5, 1, 1), x), expected

    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        g = np.array([
            [[2 + 0j, 0 + 0j], [0 + 0j, 2 + 0j]],
            [[0 + 0j, 0 - 1j], [0 + 1j, 0 + 0j]],
        ], dtype=dt)
        x = np.array([1 + 1j, 2 - 1j, 3 + 0j, 4 - 1j], dtype=dt)
        y = np.empty_like(x)
        y[0] = 2 * x[0]
        y[1] = 2 * x[1]
        y[2] = -1j * x[3]
        y[3] = 1j * x[2]
        yield _manual('block-order-and-offdiagonal', g, x), y

    for dtype in ('complex64', 'complex128'):
        dt = np.dtype(dtype)
        g = np.zeros((3, 2, 2), dtype=dt)
        g[1] = np.eye(2, dtype=dt)
        x = np.array([1 + 2j, 3 - 1j, 5 + 0j, -2 + 4j, 7 - 3j, 0.5 + 0.5j], dtype=dt)
        expected = np.zeros(6, dtype=dt)
        expected[2:4] = x[2:4]
        yield _manual('block-independence', g, x), expected


class BlockJacobiTests(unittest.TestCase):
    def _check_numpy_case(self, case, expected, tol):
        before = {k: v.copy() for k, v in case.arrays.items()}
        for key in ('default', 'numpy_roll'):
            out = get_operator(OP, 'numpy', key)(**case.arrays, **case.params)
            self.assertIsInstance(out, np.ndarray)
            self.assertEqual(out.shape, expected.shape)
            self.assertEqual(out.dtype, expected.dtype)
            self.assertTrue(out.flags.c_contiguous)
            self.assertFalse(any(np.shares_memory(out, a) for a in case.arrays.values()))
            np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
        for key in case.arrays:
            np.testing.assert_array_equal(case.arrays[key], before[key])

    def test_numpy(self):
        for dtype in case_mod.DTYPES:
            tol = 3e-5 if dtype == 'complex64' else 2e-12
            for shape in case_mod.SMALL:
                case = _case(shape, dtype, 719)
                self._check_numpy_case(case, cpu_reference(case.arrays, case.params), tol)
            for extra in ((3, 1), (2, 2), (2, 8), (1, 16), (2, 32)):
                case = _case(extra, dtype, 720)
                self._check_numpy_case(case, cpu_reference(case.arrays, case.params), tol)

    def test_real_shapes(self):
        for i, shape in enumerate(case_mod.CASES):
            seed = 20270171 + i
            for dtype in case_mod.DTYPES:
                tol = 3e-5 if dtype == 'complex64' else 2e-12
                case = case_mod.make(shape, dtype, seed, {})
                self._check_numpy_case(case, cpu_reference(case.arrays, case.params), tol)

    def test_physical_checks(self):
        checks = list(physical_checks())
        self.assertTrue(checks)
        for case, expected in checks:
            self.assertIsInstance(case, Case)
            self.assertEqual(expected.shape, case.arrays['x'].shape)
            self.assertEqual(expected.dtype, case.arrays['x'].dtype)
            tol = 3e-5 if expected.dtype == np.complex64 else 2e-12
            self._check_numpy_case(case, expected, tol)

    def test_registry(self):
        self.assertIn(OP, list_operators('linalg'))
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'numpy_roll')

    def test_contract(self):
        case = _case((2, 3), 'complex64', 14)
        good = dict(case.arrays, **case.params)
        func = get_operator(OP, 'numpy')
        g = good['inv_blocks']
        x = good['x']

        bad_g = [
            g.astype(np.float32), g.astype(np.complex128),
            g[0], g[..., ::-1], g[:, :2, :],
            np.zeros((0, 3, 3), dtype=g.dtype),
            np.zeros((1, 0, 0), dtype=g.dtype),
            np.zeros((1, 33, 33), dtype=g.dtype),
            np.zeros((2, 3, 4), dtype=g.dtype),
        ]
        raw = np.empty(g.nbytes + 1, dtype=np.uint8)
        bad_g.append(raw[1:].view(g.dtype).reshape(g.shape))
        for bad in bad_g:
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'inv_blocks': bad})

        bad_x = [
            x.astype(np.float32), x.astype(np.complex128),
            x.reshape(2, 3), x[:-1], x[::-1],
        ]
        rawx = np.empty(x.nbytes + 1, dtype=np.uint8)
        bad_x.append(rawx[1:].view(x.dtype).reshape(x.shape))
        for bad in bad_x:
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'x': bad})

        with self.assertRaises((TypeError, ValueError)):
            func(**good, backend='cpu')
        with self.assertRaises(ValueError):
            func(**good, implementation='missing')
        with self.assertRaises(ValueError):
            func(**good, implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
        import cupy as cp

        stream = cp.cuda.Stream(non_blocking=True)

        def check(case, expected):
            tol = 3e-5 if case.arrays['x'].dtype == np.complex64 else 2e-12
            with stream:
                arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                snapshots = {k: v.copy() for k, v in arrays.items()}
                for key in ('default', 'cuda_b256'):
                    out = get_operator(OP, 'cuda', key)(**arrays, **case.params)
                    stream.synchronize()
                    self.assertEqual(out.shape, expected.shape)
                    self.assertEqual(out.dtype, expected.dtype)
                    self.assertTrue(out.flags.c_contiguous)
                    self.assertFalse(any(cp.may_share_memory(out, v) for v in arrays.values()))
                    np.testing.assert_allclose(out.get(), expected, rtol=tol, atol=tol)
                    for name in arrays:
                        np.testing.assert_array_equal(arrays[name].get(), snapshots[name].get())

        for dtype in case_mod.DTYPES:
            for shape in case_mod.SMALL:
                case = _case(shape, dtype, 719)
                check(case, cpu_reference(case.arrays, case.params))
            for extra in ((3, 1), (2, 2), (2, 8), (1, 16), (2, 32)):
                case = _case(extra, dtype, 720)
                check(case, cpu_reference(case.arrays, case.params))
            for i, shape in enumerate(case_mod.CASES):
                case = case_mod.make(shape, dtype, 20270171 + i, {})
                check(case, cpu_reference(case.arrays, case.params))
        for case, expected in physical_checks():
            check(case, expected)


if __name__ == '__main__':
    unittest.main()
