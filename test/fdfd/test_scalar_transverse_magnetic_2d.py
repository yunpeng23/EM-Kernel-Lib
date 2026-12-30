"""Independent oracle, exact physics cases and registered API regression."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import make_case, validation_cases

OP = 'fdfd.scalar_transverse_magnetic_2d'
FIRST = 'u'


def cpu_reference(a, p):
    omega = p['omega']
    gamma = a['sigma'].astype(np.complex128) + 1j * omega * a['epsilon'].astype(np.float64)
    u = a['u'].astype(np.complex128)
    out = 1j * omega * p['mu'] * u
    for k, step in enumerate(p['spacing']):
        v = np.moveaxis(u, k, 0)
        g = np.moveaxis(gamma, k, 0)
        dest = np.moveaxis(out, k, 0)
        # Assemble each internal face once with opposite contributions.
        f = (v[:-1] - v[1:]) / ((step**2 / 2) * (g[:-1] + g[1:]))
        dest[:-1] += f
        dest[1:] -= f
        edge = (v[-1] - v[0]) / ((step**2 / 2) * (g[-1] + g[0]))
        dest[-1] += edge
        dest[0] -= edge
    return out.astype(a['u'].dtype)


def physical_checks():
    for mode in ((0, 0), (2, 3)):
        case = make_case(OP, (7, 9), 'complex128', 17)
        case.name = 'TM-Fourier-' + str(mode)
        a, p = case.arrays, case.params
        a['sigma'].fill(.3)
        a['epsilon'].fill(2)
        x, z = np.indices((7, 9))
        a['u'][:] = np.exp(2j * np.pi * (mode[0] * x / 7 + mode[1] * z / 9))
        lam = 4 * sum((np.sin(np.pi * m / n) / h)**2 for m, n, h in zip(mode, (7, 9), p['spacing']))
        yield case, (lam / (.3 + 2j * p['omega']) + 1j * p['omega'] * p['mu']) * a['u']
    case = make_case(OP, (2, 1), 'complex128', 101)
    case.name = 'TM-jump-double-face'
    case.params.update(omega=1., mu=1., spacing=[1., 1.])
    case.arrays['sigma'][:, 0] = [0, 2]
    case.arrays['epsilon'].fill(1)
    case.arrays['u'][:, 0] = [1, 0]
    yield case, np.array([[1 + 0j], [-1 + 1j]])


class TestOperator(unittest.TestCase):
    def test_numpy_and_analytic(self):
        f = get_operator(OP, 'numpy')
        for case, expected in physical_checks():
            np.testing.assert_allclose(f(**case.arrays, **case.params), expected, rtol=2e-12, atol=2e-12)
        for case in validation_cases(OP):
            tol = 3e-5 if case.arrays[FIRST].real.dtype == np.float32 else 2e-12
            np.testing.assert_allclose(f(**case.arrays, **case.params),
                                       cpu_reference(case.arrays, case.params), rtol=tol, atol=tol)

    def test_bad_metadata(self):
        case = validation_cases(OP)[-1]
        a, p = case.arrays, case.params
        f = get_operator(OP, 'numpy')
        for spacing in ([0.] * len(p['spacing']), [np.inf] * len(p['spacing']), [], [1e-330] * len(p['spacing'])):
            with self.assertRaises(ValueError):
                f(**a, **dict(p, spacing=spacing))
        for field in (a[FIRST][..., :0], a[FIRST][..., ::-1], a[FIRST].astype(np.int32)):
            with self.assertRaises((TypeError, ValueError)):
                f(**dict(a, **{FIRST: field}), **p)
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_device(self):
        import cupy as cp
        stream = cp.cuda.Stream(non_blocking=True)
        for case in validation_cases(OP):
            expected = cpu_reference(case.arrays, case.params)
            tol = 3e-5 if expected.real.dtype == np.float32 else 2e-12
            with stream:
                arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                for key in ['default', *list_implementations(OP, 'cuda')]:
                    out = get_operator(OP, 'cuda', key)(**arrays, **case.params)
                    self.assertEqual(out.dtype, expected.dtype)
                    self.assertFalse(any(cp.may_share_memory(out, a) for a in arrays.values()))
                    np.testing.assert_allclose(out.get(), expected, atol=tol, rtol=tol)
                for k, v in arrays.items():
                    np.testing.assert_array_equal(v.get(), case.arrays[k])
