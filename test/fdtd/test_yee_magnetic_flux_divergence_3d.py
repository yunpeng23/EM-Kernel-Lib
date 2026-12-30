"""Independent oracle, exact physics cases and registered API regression."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import make_case, validation_cases

OP = 'fdtd.yee_magnetic_flux_divergence_3d'
FIRST = 'h'


def cpu_reference(a, p):
    result = np.zeros(a['h'].shape[1:], dtype=np.float64)
    for k, step in enumerate(p['spacing']):
        field = np.multiply(a['mu'][k], a['h'][k], dtype=np.float64)
        result += np.diff(field, axis=k, append=field.take([0], axis=k)) / step
    return result.astype(a['h'].dtype)


def physical_checks():
    for axis in range(3):
        case = make_case(OP, (3, 4, 5), 'float64', 101 + axis)
        case.name = f'face-{axis}'
        a = case.arrays
        a['h'].fill(0)
        np.moveaxis(a['h'][axis], axis, 0)[0] = 1 / np.moveaxis(a['mu'][axis], axis, 0)[0]
        expected = np.zeros_like(a['h'][0])
        view = np.moveaxis(expected, axis, 0)
        view[0], view[-1] = -1 / case.params['spacing'][axis], 1 / case.params['spacing'][axis]
        yield case, expected
    case = make_case(OP, (7, 9, 11), 'float64', 19)
    case.name = 'divergence-of-curl'
    a = case.arrays
    from emkernels.registry import get_operator
    a['h'] = get_operator('fdtd.yee_magnetic_field_update_3d', 'numpy')(
        a['h'], np.zeros_like(a['h']), a['mu'], case.params['spacing'], .1)
    yield case, np.zeros_like(a['h'][0])
    case = make_case(OP, (5, 3, 2), 'float64', 21)
    case.name = 'constant-flux'
    case.arrays['h'] = 2 / case.arrays['mu']
    yield case, np.zeros_like(case.arrays['h'][0])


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

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_periodic_conservation(self):
        import cupy as cp
        case = make_case(OP, (9, 13, 7), 'float64', 887)
        h, mu = (cp.asarray(case.arrays[k]) for k in ('h', 'mu'))
        spacing = case.params['spacing']
        e = cp.sin(h)
        f = get_operator(OP, 'cuda')
        before = f(h, mu, spacing)
        self.assertAlmostEqual(float(before.sum()), 0., places=10)
        h_next = get_operator('fdtd.yee_magnetic_field_update_3d', 'cuda')(e, h, mu, spacing, .04)
        cp.testing.assert_allclose(f(h_next, mu, spacing), before, atol=2e-12, rtol=2e-12)
