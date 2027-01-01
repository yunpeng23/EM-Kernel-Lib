"""Independent double precision reference and physical limit checks."""
import os
import unittest

import numpy as np

from emkernels.test.fem import case_nedelec_basis_curl as case_mod

OP = 'fem.nedelec_basis_curl'
SHAPE = (7,)
OUT_SHAPE = (6, 3)

_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64)
_GRAD = np.array([[-1., -1., -1.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], dtype=np.float64)
_a = _GRAD[_EDGES[:, 0]]
_b = _GRAD[_EDGES[:, 1]]
_UNIT_CURL = 2.0 * np.stack((
    _a[:, 1] * _b[:, 2] - _a[:, 2] * _b[:, 1],
    _a[:, 2] * _b[:, 0] - _a[:, 0] * _b[:, 2],
    _a[:, 0] * _b[:, 1] - _a[:, 1] * _b[:, 0],
), axis=1)


def cpu_reference(arrays, params):
    jac = arrays['jacobian']
    mat = jac.astype(np.float64, copy=False)
    det = np.linalg.det(mat.transpose(2, 0, 1))
    out = np.einsum('ijn,ej->ein', mat, _UNIT_CURL) / det[None, None, :]
    return out.astype(jac.dtype, copy=False)


def _element_case(jacobian, name, m=5, seed=201):
    case = case_mod.make((m,), 'float64', seed, {})
    case.arrays['jacobian'][:] = jacobian[:, :, None]
    case.name = name
    return case


def physical_checks():
    base = _UNIT_CURL
    m = 5
    yield _element_case(np.eye(3), 'unit-tetrahedron', m, 201), np.repeat(base[:, :, None], m, axis=2)
    scale = 2.5
    yield _element_case(scale * np.eye(3), 'uniform-scaling', m, 202), np.repeat((base / (scale * scale))[:, :, None], m, axis=2)
    theta = 0.41
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0]])
    rotated = np.einsum('ik,ek->ei', rot, base) / (scale * scale)
    yield _element_case(scale * rot, 'rotation-scaling', m, 203), np.repeat(rotated[:, :, None], m, axis=2)
    diag = np.array([2.0, 3.0, 4.0])
    diagonal = base * (diag / np.prod(diag))[None, :]
    yield _element_case(np.diag(diag), 'anisotropic-scaling', m, 204), np.repeat(diagonal[:, :, None], m, axis=2)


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

    def test_contract(self):
        from emkernels.registry import get_operator
        case = case_mod.make(SHAPE, 'float32', 14, case_mod.PARAMS)
        field = 'jacobian'
        v = case.arrays[field]
        call = get_operator(OP, 'numpy')
        for bad in (
            v.astype(np.int32),
            np.asfortranarray(v),
            v[..., ::-1],
            v[..., :0],
            v[:, 0, :],
        ):
            with self.assertRaises((TypeError, ValueError)):
                call(**{**case.arrays, field: bad}, **case.params)
        with self.assertRaises(ValueError):
            get_operator(OP, 'missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_contract_cuda(self):
        import cupy as cp
        from emkernels.registry import get_operator
        case = case_mod.make(SHAPE, 'float32', 14, case_mod.PARAMS)
        v = cp.asarray(case.arrays['jacobian'])
        call = get_operator(OP, 'cuda')
        for bad in (
            v.astype(cp.int32),
            cp.asfortranarray(v),
            v[..., ::-1],
            v[..., :0],
            v[:, 0, :],
        ):
            with self.assertRaises((TypeError, ValueError)):
                call(jacobian=bad)
        with self.assertRaises((TypeError, ValueError)):
            call(jacobian=case.arrays['jacobian'])

    def test_small_shapes_numpy(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        shapes = list(case_mod.SMALL) + [(2,), (17,)]
        for dtype in case_mod.DTYPES:
            for i, shape in enumerate(shapes):
                case = case_mod.make(shape, dtype, 31 + i, case_mod.PARAMS)
                jac = case.arrays['jacobian']
                before = jac.copy()
                out = call(**case.arrays, **case.params)
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(out.shape, OUT_SHAPE + tuple(shape))
                self.assertEqual(out.dtype, jac.dtype)
                self.assertTrue(np.isfinite(out).all())
                tol = 3e-5 if out.dtype == np.float32 else 2e-12
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
                np.testing.assert_array_equal(jac, before)
                self.assertFalse(np.shares_memory(out, jac))

    def test_physical_checks(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        for case, expected in physical_checks():
            out = call(**case.arrays, **case.params)
            np.testing.assert_allclose(out, expected, rtol=2e-12, atol=2e-12)

    def test_stokes_faces(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        case = case_mod.make((3,), 'float64', 29, case_mod.PARAMS)
        curl = call(**case.arrays, **case.params)
        jac = case.arrays['jacobian']
        p = np.zeros((4, 3, curl.shape[2]), dtype=np.float64)
        p[1:, :, :] = jac.transpose(1, 0, 2)
        edges = [(int(a), int(b)) for a, b in _EDGES]
        for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            u = p[j] - p[i]
            v = p[k] - p[i]
            area = 0.5 * np.stack((
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ), axis=0)
            flux = np.einsum('ein,in->en', curl, area)
            coeff = np.zeros(6, dtype=np.float64)
            for a, b in ((i, j), (j, k), (k, i)):
                if (a, b) in edges:
                    coeff[edges.index((a, b))] += 1.0
                else:
                    coeff[edges.index((b, a))] -= 1.0
            target = np.repeat(coeff[:, None], curl.shape[2], axis=1)
            np.testing.assert_allclose(flux, target, rtol=2e-12, atol=2e-12)
