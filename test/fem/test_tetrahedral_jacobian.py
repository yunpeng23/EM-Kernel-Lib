"""Independent reference, physical checks and contract tests for fem.tetrahedral_jacobian."""
import json
import math
import os
import unittest

import numpy as np

from emkernels.test.fem.case_tetrahedral_jacobian import CASES, DTYPES, PARAMS, SMALL, make

OP = 'fem.tetrahedral_jacobian'
SHAPE = (7,)


def cpu_reference(arrays, params):
    v = arrays['vertices']
    high = v.astype(np.float64, copy=False)
    m = high.shape[2]
    out = np.empty((3, 3, m), dtype=np.float64)
    for i in range(3):
        for a in range(3):
            out[i, a] = high[a + 1, i] - high[0, i]
    return out.astype(v.dtype)



def physical_checks():
    shape = SHAPE
    cases = (
        ('unit-tetrahedron-identity', ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))),
        ('stretched-tetrahedron-diag', ((1., 0., 0.), (0., 1., 0.), (0., 0., 2.))),
        ('sheared-tetrahedron', ((2., 0., 0.), (1., 3., 0.), (0.5, -1., 4.))),
    )
    for seed, (name, edges) in enumerate(cases):
        case = make(shape, 'float64', 10 + seed, {})
        case.name = name
        v = case.arrays['vertices']
        v.fill(0.0)
        for a, vec in enumerate(edges, start=1):
            v[a, 0] = vec[0]
            v[a, 1] = vec[1]
            v[a, 2] = vec[2]
        expected = np.empty((3, 3, shape[0]), dtype=np.float64)
        for i in range(3):
            for a in range(3):
                expected[i, a] = edges[a][i]
        yield case, expected



class OperatorTest(unittest.TestCase):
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

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_stream_and_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        case = make((257,), 'float32', 13, dict(PARAMS))
        expected = cpu_reference(case.arrays, case.params)
        field = 'vertices'
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            a = {k: cp.asarray(v) for k, v in case.arrays.items()}
            out = get_operator(OP, 'cuda')(**a, **case.params)
            with self.assertRaises((TypeError, ValueError)):
                get_operator(OP, 'cuda')(**case.arrays, **case.params)
            with self.assertRaises(ValueError):
                get_operator(OP, 'cuda')(**{**a, field: a[field][..., ::-1]}, **case.params)
        stream.synchronize()
        np.testing.assert_allclose(cp.asnumpy(out), expected, rtol=3e-5, atol=3e-5)
        for key, arr in a.items():
            self.assertFalse(cp.may_share_memory(out, arr))
            np.testing.assert_array_equal(cp.asnumpy(arr), case.arrays[key])

    def test_catalog_and_shapes(self):
        from emkernels.registry import get_operator
        self.assertEqual(CASES, [(4096,), (32768,), (262144,)])
        self.assertEqual(DTYPES, ('float32', 'float64'))
        self.assertEqual(len(SMALL), 3)
        json.dumps(PARAMS)
        shapes = list(dict.fromkeys(list(SMALL) + [(1,), (2,), (7,), (257,)]))
        for dtype in DTYPES:
            call = get_operator(OP, 'numpy')
            tol = 3e-5 if dtype == 'float32' else 2e-12
            for shape in shapes + list(CASES):
                case = make(shape, dtype, 719, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                out = call(**case.arrays, **case.params)
                self.assertEqual(out.shape, expected.shape)
                self.assertEqual(out.dtype, expected.dtype)
                for key, value in case.arrays.items():
                    np.testing.assert_array_equal(value, before[key])
                    self.assertFalse(np.shares_memory(out, value))
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_affine_identity(self):
        from emkernels.registry import get_operator
        case = make((11,), 'float64', 41, dict(PARAMS))
        v = case.arrays['vertices']
        out = get_operator(OP, 'numpy')(**case.arrays, **case.params)
        for a in range(3):
            np.testing.assert_allclose(v[0] + out[:, a], v[a + 1],
                                       rtol=2e-12, atol=2e-12)


    def test_contract(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        case = make(SHAPE, 'float32', 14, dict(PARAMS))
        field = 'vertices'
        v = case.arrays[field]
        bad_values = (v.astype(np.int32), v[..., ::-1], v[..., :0],
                      np.zeros(v.shape[:-1] + (0,), np.float32),
                      np.zeros((2,) + v.shape[1:], np.float32))
        for bad in bad_values:
            with self.assertRaises((TypeError, ValueError)):
                call(**{**case.arrays, field: bad}, **case.params)
        with self.assertRaises((TypeError, ValueError)):
            call(**{**case.arrays, field: None}, **case.params)
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'numpy_roll')
