"""Independent double precision reference and physical limit checks."""
import os
import unittest

import numpy as np

from emkernels.test.fem import case_nedelec_basis as case_mod

OP = 'fem.nedelec_basis'
SHAPE = (7,)
OUT_SHAPE = (6, 3, 4)

_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], dtype=np.int64)
_GRAD = np.array([[-1., -1., -1.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], dtype=np.float64)


def _quad_lambda():
    root = np.sqrt(5.0)
    a = (5.0 + 3.0 * root) / 20.0
    b = (5.0 - root) / 20.0
    lam = np.full((4, 4), b, dtype=np.float64)
    lam[np.arange(4), np.arange(4)] = a
    return lam


def _unit_w():
    lam = _quad_lambda()
    la = lam[:, _EDGES[:, 0]]
    lb = lam[:, _EDGES[:, 1]]
    ga = _GRAD[_EDGES[:, 0]]
    gb = _GRAD[_EDGES[:, 1]]
    what = la[:, :, None] * gb[None, :, :] - lb[:, :, None] * ga[None, :, :]
    return what.transpose(1, 2, 0)


def cpu_reference(arrays, params):
    jac = arrays['jacobian']
    mat = jac.astype(np.float64, copy=False).transpose(2, 0, 1)
    jinv = np.linalg.inv(mat)
    jtinverse = jinv.transpose(0, 2, 1)
    out = np.einsum('nij,ejq->eiqn', jtinverse, _unit_w())
    return out.astype(jac.dtype, copy=False)


def _element_case(jacobian, name, m=5, seed=101):
    case = case_mod.make((m,), 'float64', seed, {})
    case.arrays['jacobian'][:] = jacobian[:, :, None]
    case.name = name
    return case


def physical_checks():
    what = _unit_w()
    m = 5
    yield _element_case(np.eye(3), 'unit-tetrahedron', m, 101), np.repeat(what[:, :, :, None], m, axis=3)
    scales = np.array([2.0, 3.0, 4.0])
    diagonal = what / scales[None, :, None]
    yield _element_case(np.diag(scales), 'diagonal-scaling', m, 102), np.repeat(diagonal[:, :, :, None], m, axis=3)
    theta = 0.37
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0]])
    rotated = np.einsum('ik,ekq->eiq', rot, diagonal)
    yield _element_case(rot @ np.diag(scales), 'rotation-scaling', m, 103), np.repeat(rotated[:, :, :, None], m, axis=3)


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

    def test_edge_moments(self):
        from emkernels.registry import get_operator
        call = get_operator(OP, 'numpy')
        case = case_mod.make((4,), 'float64', 23, case_mod.PARAMS)
        w = call(**case.arrays, **case.params)
        jac = case.arrays['jacobian']
        p = np.zeros((4, 3, jac.shape[2]), dtype=np.float64)
        p[1:, :, :] = jac.transpose(1, 0, 2)
        lam = _quad_lambda()
        design = np.empty((4, 4), dtype=np.float64)
        design[:, 0] = 1.0
        design[:, 1:] = lam[:, 1:]
        vals = w.transpose(2, 0, 1, 3).reshape(4, -1)
        coef = np.linalg.solve(design, vals).reshape(4, 6, 3, 4)
        verts = np.eye(4)[:, 1:]
        for t, (a, b) in enumerate(_EDGES):
            direction = p[b] - p[a]
            midpoint = 0.5 * (verts[a] + verts[b])
            wmid = (coef[0] + coef[1] * midpoint[0] + coef[2] * midpoint[1]
                    + coef[3] * midpoint[2])
            moment = np.einsum('ein,in->en', wmid, direction)
            target = np.zeros((6, jac.shape[2]), dtype=np.float64)
            target[t] = 1.0
            np.testing.assert_allclose(moment, target, rtol=2e-12, atol=2e-12)
