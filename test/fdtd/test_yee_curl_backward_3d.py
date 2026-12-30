"""Independent oracle, exact physics cases and registered API regression."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import make_case, validation_cases

OP = 'fdtd.yee_curl_backward_3d'
FIRST = 'field'


def cpu_reference(a, p):
    f = a['field'].astype(np.float64, copy=False)
    def diff(component, axis):
        v = f[component]
        edge = ({'append': v.take([0], axis=axis)} if 'forward' in OP
                else {'prepend': v.take([-1], axis=axis)})
        return np.diff(v, axis=axis, **edge) / p['spacing'][axis]
    return np.stack((diff(2, 1) - diff(1, 2), diff(0, 2) - diff(2, 0),
                     diff(1, 0) - diff(0, 1))).astype(a['field'].dtype)


def physical_checks():
    case = make_case(OP, (2, 3, 4), 'float64', 57)
    case.arrays['field'].fill(1)
    yield case, np.zeros_like(case.arrays['field'])
    case = make_case(OP, (2, 3, 4), 'float64', 58)
    v = case.arrays['field']
    v.fill(0)
    v[2, :, 1, :] = 1
    expected = np.zeros_like(v)
    values = [1, -1, 0] if 'forward' in OP else [0, 1, -1]
    expected[0] = np.array(values)[None, :, None] / case.params['spacing'][1]
    yield case, expected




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
