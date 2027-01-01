"""Independent reference, physical checks and contract tests for fem.tetrahedral_basis_gradient."""
import json
import math
import os
import unittest

import numpy as np

from emkernels.test.fem.case_tetrahedral_basis_gradient import CASES, DTYPES, PARAMS, SMALL, make

OP = 'fem.tetrahedral_basis_gradient'
SHAPE = (7,)


def cpu_reference(arrays, params):
    j = arrays['jacobian']
    high = j.astype(np.float64, copy=False)
    m = high.shape[2]
    inverse = np.linalg.inv(high.transpose(2, 0, 1))
    out = np.empty((4, 3, m), dtype=np.float64)
    out[1:] = inverse.transpose(1, 2, 0)
    out[0] = -out[1:].sum(axis=0)
    return out.astype(j.dtype)



def physical_checks():
    shape = SHAPE
    case = make(shape, 'float64', 10, {})
    case.name = 'unit-tetrahedron-identity'
    case.arrays['jacobian'][:] = np.eye(3)[:, :, None]
    expected = np.array([[-1., -1., -1.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    yield case, np.repeat(expected[:, :, None], shape[0], axis=2)

    case = make(shape, 'float64', 11, {})
    case.name = 'diagonal-scaled-jacobian'
    case.arrays['jacobian'][:] = np.diag([2., 4., 5.])[:, :, None]
    expected = np.array([[-.5, -.25, -.2], [.5, 0., 0.], [0., .25, 0.], [0., 0., .2]])
    yield case, np.repeat(expected[:, :, None], shape[0], axis=2)

    case = make(shape, 'float64', 12, {})
    case.name = 'triangular-known-inverse'
    case.arrays['jacobian'][:] = np.array([[2., 1., 0.], [0., 3., 1.], [0., 0., 4.]])[:, :, None]
    expected = np.array([
        [-0.5, -1.0 / 6.0, -5.0 / 24.0],
        [0.5, -1.0 / 6.0, 1.0 / 24.0],
        [0.0, 1.0 / 3.0, -1.0 / 12.0],
        [0.0, 0.0, 0.25],
    ])
    yield case, np.repeat(expected[:, :, None], shape[0], axis=2)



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
        field = 'jacobian'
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
                case = make(shape, dtype, 721, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                out = call(**case.arrays, **case.params)
                self.assertEqual(out.shape, expected.shape)
                self.assertEqual(out.dtype, expected.dtype)
                for key, value in case.arrays.items():
                    np.testing.assert_array_equal(value, before[key])
                    self.assertFalse(np.shares_memory(out, value))
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_gradient_identities(self):
        from emkernels.registry import get_operator
        case = make((11,), 'float64', 43, dict(PARAMS))
        j = case.arrays['jacobian']
        g = get_operator(OP, 'numpy')(**case.arrays, **case.params)
        np.testing.assert_allclose(g.sum(axis=0), 0.0, rtol=0.0, atol=2e-12)
        for a in range(1, 4):
            projected = np.einsum('krn,kn->rn', j, g[a])
            expected = np.eye(3)[:, a - 1][:, None]
            np.testing.assert_allclose(projected, np.broadcast_to(expected, projected.shape),
                                       rtol=2e-12, atol=2e-12)


    def test_contract(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        case = make(SHAPE, 'float32', 14, dict(PARAMS))
        field = 'jacobian'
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
