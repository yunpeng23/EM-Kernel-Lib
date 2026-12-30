"""Independent oracle, exact physics cases and registered API regression."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import make_case, validation_cases

OP = 'fdtd.yee_electric_field_update_with_current_3d'
FIRST = 'e'


def cpu_reference(a, p):
    steps, dt = p['spacing'], p['dt']
    def diff(c, k):
        f = a['h'][c].astype(np.float64)
        return np.diff(f, axis=k, prepend=f.take([-1], axis=k)) / steps[k]
    out = np.empty_like(a['e'])
    for c, (u, i, v, j) in enumerate(((2, 1, 1, 2), (0, 2, 2, 0), (1, 0, 0, 1))):
        e = a['e'][c].astype(np.float64)
        sigma = a['sigma'][c].astype(np.float64)
        rhs = diff(u, i) - diff(v, j) - a['j'][c] - sigma * e
        out[c] = e + dt * rhs / (a['epsilon'][c] + .5 * dt * sigma)
    return out


def physical_checks():
    from emkernels.registry import get_operator
    case = make_case(OP, (9, 5, 7), 'float64', 19)
    case.name = 'zero-impressed-current'
    a = case.arrays
    a['j'].fill(0)
    yield case, get_operator('fdtd.yee_electric_field_update_3d', 'numpy')(
        a['e'], a['h'], a['epsilon'], a['sigma'], **case.params)
    case = make_case(OP, (4, 6, 7), 'float64', 5)
    case.name = 'conduction-and-source'
    a = case.arrays
    for key, value in dict(h=1, sigma=2, epsilon=3, e=4, j=2).items():
        a[key].fill(value)
    case.params['dt'] = 1.
    yield case, np.full_like(a['e'], 1.5)
    case = make_case(OP, (5, 4, 3), 'float64', 23)
    case.name = 'backward-periodic-Hz'
    a = case.arrays
    for key, value in dict(h=0, sigma=0, epsilon=1, e=0, j=0).items():
        a[key].fill(value)
    a['h'][2, :, -1, :] = 1
    out = np.zeros_like(a['e'])
    out[0, :, -1, :] = case.params['dt'] / case.params['spacing'][1]
    out[0, :, 0, :] = -out[0, :, -1, :]
    yield case, out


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
