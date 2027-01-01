"""Independent double precision reference, physical identities and contract checks."""
import os
import unittest

import numpy as np

from .case_edge_element_stiffness_matrix import CASES, DTYPES, PARAMS, SMALL, make

OP = 'fem.edge_element_stiffness_matrix'
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
# curl N_ij = 2 grad lambda_i x grad lambda_j, volume = 1/6
_UNIT_K = 2.0 * np.array([
    [4.0, -2.0, -2.0, 2.0, 2.0, 0.0],
    [-2.0, 4.0, -2.0, -2.0, 0.0, 2.0],
    [-2.0, -2.0, 4.0, 0.0, -2.0, -2.0],
    [2.0, -2.0, 0.0, 2.0, 0.0, 0.0],
    [2.0, 0.0, -2.0, 0.0, 2.0, 0.0],
    [0.0, 2.0, -2.0, 0.0, 0.0, 2.0],
], dtype=np.float64) / 6.0


def _rotation_matrix():
    c, s = np.cos(0.37), np.sin(0.37)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    return rz @ rx


def cpu_reference(arrays, params):
    jacobian = arrays['jacobian']
    beta = arrays['beta']
    dtype = jacobian.dtype
    j = jacobian.astype(np.float64, copy=False).transpose(2, 0, 1)
    det = np.linalg.det(j)
    g = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    edges = np.asarray(EDGES, dtype=np.int64)
    cref = 2.0 * np.cross(g[edges[:, 0]], g[edges[:, 1]])
    c = np.einsum('nij,ej->nei', j, cref) / det[:, None, None]
    count = j.shape[0]
    stiffness = np.zeros((count, 6, 6), dtype=np.float64)
    scale = beta.astype(np.float64) * det / 6.0
    for e in range(6):
        for f in range(e, 6):
            value = np.einsum('ni,ni->n', c[:, e, :], c[:, f, :]) * scale
            stiffness[:, e, f] = value
            if f != e:
                stiffness[:, f, e] = value
    return np.ascontiguousarray(np.transpose(stiffness, (1, 2, 0)), dtype=dtype)


def physical_checks():
    unit_case = make((2,), 'float64', 31, {})
    unit_case.name = 'unit-tetrahedron'
    unit_case.arrays['jacobian'][:] = np.eye(3)[:, :, None]
    unit_case.arrays['beta'][:] = 1.0
    yield unit_case, np.repeat(_UNIT_K[:, :, None], 2, axis=2)

    scaled_case = make((3,), 'float64', 32, {})
    scaled_case.name = 'scaled-rotated-tetrahedra'
    scales = np.array([0.5, 1.25, 2.0])
    beta = np.array([1.5, 0.8, 2.2])
    rot = _rotation_matrix()
    jac = (scales[:, None, None] * rot[None, :, :]).transpose(1, 2, 0)
    scaled_case.arrays['jacobian'][:] = jac
    scaled_case.arrays['beta'][:] = beta
    expected = np.stack([(beta[i] / scales[i]) * _UNIT_K for i in range(3)], axis=2)
    yield scaled_case, expected

    zero_case = make((2,), 'float64', 33, {})
    zero_case.name = 'zero-beta'
    zero_case.arrays['beta'][:] = 0.0
    yield zero_case, np.zeros((6, 6, 2), dtype=np.float64)


class OperatorTest(unittest.TestCase):
    def _check(self, candidate, case, device, expected=None):
        arrays = device.prepare(case.arrays)
        before = {k: device.to_host(v).copy() for k, v in arrays.items()}
        if expected is None:
            expected = cpu_reference(case.arrays, case.params)
        out = candidate.run(arrays, case.params)
        device.sync()
        actual = device.to_host(out)
        for key, value in arrays.items():
            np.testing.assert_array_equal(device.to_host(value), before[key])
        for value in arrays.values():
            if device.xp is np:
                shared = np.may_share_memory(out, value)
            else:
                shared = out.data.ptr == value.data.ptr
            if shared:
                raise AssertionError('output aliases input')
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise AssertionError('output shape or dtype mismatch')
        if not np.isfinite(actual).all():
            raise AssertionError('non-finite output')
        rtol, atol = (3e-5, 3e-5) if actual.dtype == np.float32 else (2e-12, 2e-12)
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)

    def run_backend(self, backend):
        from emkernels.registry.candidates import candidates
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
            for dtype in DTYPES:
                for i, shape in enumerate(SMALL):
                    self._check(candidate, make(shape, dtype, 600 + i, PARAMS), device)
                for i, shape in enumerate(CASES):
                    self._check(candidate, make(shape, dtype, 900 + i, PARAMS), device)
            for case, expected in physical_checks():
                self._check(candidate, case, device, expected)

    def test_numpy(self):
        self.run_backend('numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            self.run_backend('cuda')

    def test_contract(self):
        from emkernels.registry import get_operator
        case = make((7,), 'float32', 14, PARAMS)
        j = case.arrays['jacobian']
        c = case.arrays['beta']
        call = get_operator(OP, 'numpy')
        bad = [
            (j.astype(np.int32), c),
            (j[..., ::-1], c),
            (j[..., :0], c[:0]),
            (j[..., 0], c),
            (j, c.astype(np.int32)),
            (j, c[::-1]),
            (j, c[:-1]),
            (j.astype(np.float64), c),
        ]
        for jac, coef in bad:
            with self.assertRaises((TypeError, ValueError)):
                call(jac, coef)
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'bogus')
        from emkernels.ops.fem.edge_element_stiffness_matrix import edge_element_stiffness_matrix
        with self.assertRaises(ValueError):
            edge_element_stiffness_matrix(j, c, backend='metal')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        case = make((7,), 'float32', 15, PARAMS)
        j = cp.asarray(case.arrays['jacobian'])
        c = cp.asarray(case.arrays['beta'])
        call = get_operator(OP, 'cuda')
        bad_j = cp.zeros((3, 3, 14), dtype=cp.float32)[:, :, ::2]
        bad_c = cp.zeros(14, dtype=cp.float32)[::2]
        bad = [
            (j.astype(cp.int32), c),
            (bad_j, c),
            (j, bad_c),
            (j, c.astype(cp.float64)),
            (j[..., :0], c[:0]),
            (j[..., 0], c),
        ]
        for jac, coef in bad:
            with self.assertRaises((TypeError, ValueError)):
                call(jac, coef)

    def test_routes(self):
        from emkernels.registry import get_operator
        from emkernels.ops.fem.edge_element_stiffness_matrix import edge_element_stiffness_matrix
        case = make((5,), 'float64', 21, PARAMS)
        expected = cpu_reference(case.arrays, case.params)
        outputs = [
            edge_element_stiffness_matrix(case.arrays['jacobian'], case.arrays['beta']),
            edge_element_stiffness_matrix(case.arrays['jacobian'], case.arrays['beta'],
                     backend='numpy', implementation='numpy_roll'),
            get_operator(OP, 'numpy')(**case.arrays, **case.params),
            get_operator(OP, 'numpy', 'numpy_roll')(**case.arrays, **case.params),
        ]
        for out in outputs:
            self.assertEqual(out.shape, expected.shape)
            self.assertEqual(out.dtype, expected.dtype)
            np.testing.assert_allclose(out, expected, rtol=2e-12, atol=2e-12)

    def test_physical_identities(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                             [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        case = make((1,), 'float64', 41, {})
        case.arrays['jacobian'][:] = np.eye(3)[:, :, None]
        case.arrays['beta'][:] = 1.0
        stiff = call(**case.arrays)
        np.testing.assert_array_equal(stiff, stiff.transpose(1, 0, 2))
        self.assertAlmostEqual(float(stiff[0, 0, 0]), 4.0 / 3.0, places=12)
        eigenvalues = np.linalg.eigvalsh(stiff[:, :, 0])
        self.assertGreaterEqual(float(eigenvalues.min()), -2e-12)
        self.assertLessEqual(int(np.sum(np.abs(eigenvalues) > 1e-10)), 3)
        for axis in range(3):
            c = np.zeros(3)
            c[axis] = 1.0
            dof = np.array([c @ (vertices[vb] - vertices[va]) for va, vb in EDGES])
            residual = stiff[:, :, 0] @ dof
            np.testing.assert_allclose(residual, np.zeros(6), rtol=0.0, atol=2e-12)
        zero_case = make((2,), 'float64', 42, {})
        zero_case.arrays['beta'][:] = 0.0
        np.testing.assert_array_equal(call(**zero_case.arrays), np.zeros((6, 6, 2)))
        s = 2.5
        scaled = make((1,), 'float64', 43, {})
        scaled.arrays['jacobian'][:] = (s * np.eye(3))[:, :, None]
        scaled.arrays['beta'][:] = 1.7
        scaled_stiff = call(**scaled.arrays)
        np.testing.assert_allclose(scaled_stiff[:, :, 0], (1.7 / s) * stiff[:, :, 0],
                                   rtol=2e-12, atol=2e-12)
