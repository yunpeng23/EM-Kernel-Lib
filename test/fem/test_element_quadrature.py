"""Independent reference, physical checks and contract tests for fem.element_quadrature."""
import json
import math
import os
import unittest

import numpy as np

from emkernels.test.fem.case_element_quadrature import CASES, DTYPES, PARAMS, SMALL, make

OP = 'fem.element_quadrature'
SHAPE = (7,)


def cpu_reference(arrays, params):
    vertices = arrays['vertices']
    v = vertices.astype(np.float64, copy=False)
    m = v.shape[2]
    a = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
    b = (5.0 - math.sqrt(5.0)) / 20.0
    lam = np.full((4, 4), b, dtype=np.float64)
    np.fill_diagonal(lam, a)
    points = np.einsum('qv,vkn->qkn', lam, v)
    j0 = v[1] - v[0]
    j1 = v[2] - v[0]
    j2 = v[3] - v[0]
    det = (j0[0]*(j1[1]*j2[2]-j1[2]*j2[1])
           - j1[0]*(j0[1]*j2[2]-j2[1]*j0[2])
           + j2[0]*(j0[1]*j1[2]-j1[1]*j0[2]))
    out = np.empty((7, 4, m), dtype=np.float64)
    out[0:3] = points.transpose(1, 0, 2)
    out[3:7] = (det / 24.0)[None, None, :]
    return out.astype(vertices.dtype)



def physical_checks():
    shape = SHAPE
    a = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
    b = (5.0 - np.sqrt(5.0)) / 20.0
    lam = np.full((4, 4), b, dtype=np.float64)
    np.fill_diagonal(lam, a)

    def expected(vertices, det):
        points = np.einsum('qv,vkn->qkn', lam, vertices)
        out = np.empty((7, 4, vertices.shape[2]), dtype=np.float64)
        out[0:3] = points.transpose(1, 0, 2)
        out[3:7] = det / 24.0
        return out

    cases = (
        ('unit-tetrahedron-quadrature', (0.0, 0.0, 0.0),
         ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), 1.0),
        ('stretched-tetrahedron-quadrature', (0.0, 0.0, 0.0),
         ((1., 0., 0.), (0., 1., 0.), (0., 0., 2.)), 2.0),
        ('sheared-translated-tetrahedron-quadrature', (0.5, -0.25, 1.0),
         ((2., 0., 0.), (1., 3., 0.), (0.5, -1., 4.)), 24.0),
    )
    for seed, (name, p0, cols, det) in enumerate(cases):
        case = make(shape, 'float64', 10 + seed, {})
        case.name = name
        v = case.arrays['vertices']
        v[:] = 0.0
        v[:, 0, :] = p0[0]
        v[:, 1, :] = p0[1]
        v[:, 2, :] = p0[2]
        for a_idx, col in enumerate(cols, start=1):
            v[a_idx, 0, :] += col[0]
            v[a_idx, 1, :] += col[1]
            v[a_idx, 2, :] += col[2]
        yield case, expected(v, det)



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
                case = make(shape, dtype, 723, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                out = call(**case.arrays, **case.params)
                self.assertEqual(out.shape, expected.shape)
                self.assertEqual(out.dtype, expected.dtype)
                for key, value in case.arrays.items():
                    np.testing.assert_array_equal(value, before[key])
                    self.assertFalse(np.shares_memory(out, value))
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_polynomial_exactness_and_affine_scaling(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        case = make((4,), 'float64', 47, dict(PARAMS))
        v = case.arrays['vertices']
        v[:] = 0.0
        v[1, 0] = 1.0
        v[2, 1] = 1.0
        v[3, 2] = 1.0
        out = call(**case.arrays, **case.params)
        self.assertEqual(out.shape, (7, 4, 4))
        np.testing.assert_allclose(out[3:7], np.broadcast_to(out[3:7, :1, :], out[3:7].shape),
                                   rtol=2e-12, atol=2e-12)
        pts = out[0:3]
        w = out[3, :, :]
        lam = np.empty((4, 4, 4), dtype=np.float64)
        lam[1] = pts[0]
        lam[2] = pts[1]
        lam[3] = pts[2]
        lam[0] = 1.0 - pts[0] - pts[1] - pts[2]
        np.testing.assert_allclose(w.sum(axis=0), 1.0 / 6.0,
                                   rtol=2e-12, atol=2e-12)
        for i in range(4):
            np.testing.assert_allclose((w * lam[i]).sum(axis=0), 1.0 / 24.0,
                                       rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose((w * lam[i] ** 2).sum(axis=0), 1.0 / 60.0,
                                       rtol=2e-12, atol=2e-12)
            for j in range(i + 1, 4):
                np.testing.assert_allclose((w * lam[i] * lam[j]).sum(axis=0),
                                           1.0 / 120.0, rtol=2e-12, atol=2e-12)
        case = make((6,), 'float64', 49, dict(PARAMS))
        v = case.arrays['vertices']
        out = call(**case.arrays, **case.params)
        j0 = v[1] - v[0]
        j1 = v[2] - v[0]
        j2 = v[3] - v[0]
        det = (j0[0]*(j1[1]*j2[2]-j1[2]*j2[1])
               - j1[0]*(j0[1]*j2[2]-j2[1]*j0[2])
               + j2[0]*(j0[1]*j1[2]-j1[1]*j0[2]))
        np.testing.assert_allclose(out[3, :, :].sum(axis=0), det / 6.0,
                                   rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(out[3:7], np.broadcast_to((det / 24.0)[None, None, :], out[3:7].shape),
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
