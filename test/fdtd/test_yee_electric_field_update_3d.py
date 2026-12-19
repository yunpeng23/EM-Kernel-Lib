"""Independent electric-edge oracle, discrete field identities and entry tests."""
import os
import unittest
import numpy as np

from ... import fdtd, get_operator, list_operators
from ...workloads import make_case, development_task, validate_task

NAME = 'fdtd.yee_electric_field_update_3d'


def cpu_reference(a, p):
    """Float64 slice differences, independent of both device indexing and roll."""
    e, (hx, hy, hz) = a['e'], a['h']
    dx, dy, dz = p['spacing']
    out = np.empty_like(e)
    dt = float(p['dt'])

    def backward(field, axis, step):
        x = np.moveaxis(field, axis, 0)
        diff = np.empty(x.shape, dtype=np.float64)
        np.subtract(x[1:], x[:-1], dtype=np.float64, out=diff[1:])
        np.subtract(x[0], x[-1], dtype=np.float64, out=diff[0])
        diff /= step
        return np.moveaxis(diff, 0, axis)

    def update(c, curl):
        eps = a['epsilon'][c].astype(np.float64)
        half = a['sigma'][c].astype(np.float64) * (dt / 2)
        # Incremental form of the trapezoidal conductivity update.
        old = e[c].astype(np.float64)
        out[c] = old + (dt * curl - 2 * half * old) / (eps + half)

    update(0, backward(hz, 1, dy) - backward(hy, 2, dz))
    update(1, backward(hx, 2, dz) - backward(hz, 0, dx))
    update(2, backward(hy, 0, dx) - backward(hx, 1, dy))
    return out


def physical_checks():
    for dtype in ('float32', 'float64'):
        for loss in (0., 1., 12.):
            case = make_case(NAME, (3, 4, 5), dtype, 111)
            case.arrays['h'].fill(2)
            case.arrays['epsilon'].fill(2)
            case.arrays['sigma'].fill(loss)
            case.params['dt'] = 1.
            case.name = f'constant-H/sigma={loss}/{dtype}'
            yield case, case.arrays['e'] * ((4 - loss) / (4 + loss))
        shape = (5, 7, 9)
        # Curl of a plane wave = discrete derivative vector cross polarization.
        for axis in range(3):
            wave = 2 * np.pi / shape[axis]
            phase = np.exp(1j * wave * np.indices(shape)[axis])
            for part in ('real', 'imag'):
                case = make_case(NAME, shape, dtype, 832)
                a = case.arrays
                a['e'].fill(0)
                a['epsilon'].fill(1)
                a['sigma'].fill(0)
                case.params['dt'] = 1.
                pol = np.array([1., -2., 3.])
                a['h'][:] = pol[:, None, None, None] * getattr(phase, part)
                cross = np.cross(np.eye(3)[axis], pol)
                deriv = phase * (1 - np.exp(-1j * wave)) / case.params['spacing'][axis]
                expected = cross[:, None, None, None] * getattr(deriv, part)
                case.name = f'Fourier/{axis}/{part}/{dtype}'
                yield case, expected.astype(dtype)


class ElectricStepTests(unittest.TestCase):
    def test_registry_and_shapes(self):
        self.assertIn(NAME, list_operators('fdtd'))
        task = development_task(NAME, 'cuda')
        self.assertEqual(task['cases'], [[n] * 3 for n in (64, 128, 256)])
        self.assertEqual((task['seed'], task['dtype']), (20261219, 'float32'))
        for invalid in [dict(dtype='complex64'), dict(cases=[[4, 4]]),
                        dict(parameters={'dt': 0}), dict(parameters={'spacing': [1, 2]})]:
            with self.assertRaises(ValueError):
                validate_task(dict(task, **invalid), development=True)

    def test_pointwise_oracle_and_boundary_impulse(self):
        case = make_case(NAME, (3, 4, 5), 'float64', 42)
        a, p = case.arrays, case.params
        a['h'].fill(0)
        a['h'][:, -1, -1, -1] = [1, 2, 3]
        expected = cpu_reference(a, p)
        for c, i, j, k in np.ndindex(expected.shape):
            q = (c, i, j, k)
            rot = 0.
            for sign, axis, field in [(1, (c+1)%3, (c+2)%3), (-1, (c+2)%3, (c+1)%3)]:
                prev = [i, j, k]
                prev[axis] = (prev[axis] - 1) % expected.shape[axis+1]
                rot += sign * (a['h'][field, i, j, k] - a['h'][(field, *prev)]) / p['spacing'][axis]
            den = 2 * a['epsilon'][q] + p['dt'] * a['sigma'][q]
            value = ((2 * a['epsilon'][q] - p['dt'] * a['sigma'][q]) * a['e'][q] + 2*p['dt']*rot) / den
            self.assertAlmostEqual(expected[q], value, places=12)
        np.testing.assert_allclose(fdtd.yee_electric_field_update_3d(**a, **p), expected,
                                   rtol=2e-12, atol=2e-12)

    def test_invalid_samples_rejected_outside_hot_path(self):
        from ..validation import check
        from ...registry.candidates import candidates

        class Host:
            name = 'numpy'
            operator = NAME

        for key, value in [('e', np.nan), ('h', np.inf), ('epsilon', 0.), ('sigma', -1.)]:
            case = make_case(NAME, (1, 2, 3), 'float64', 11)
            case.arrays[key][0, 0, 0, 0] = value
            with self.assertRaisesRegex(ValueError, 'invalid field or material'):
                check(candidates(NAME, Host())[0], case, Host())

    def test_bad_inputs(self):
        case = make_case(NAME, (3, 4, 5), 'float32', 42)
        kwargs = dict(**case.arrays, **case.params)
        call = get_operator(NAME, 'numpy')
        for changes in [dict(dt=0), dict(dt=np.inf), dict(dt=1e-99), dict(spacing=(1, np.nan, 2)),
                        dict(spacing=(1, 2)), dict(h=kwargs['h'][:, :, :, ::-1]),
                        dict(e=kwargs['e'][:, :0]), dict(e=np.zeros((3, 3, 2, 1), np.float32))]:
            with self.assertRaises(ValueError):
                call(**dict(kwargs, **changes))
        with self.assertRaises(TypeError):
            fdtd.yee_electric_field_update_3d(**dict(kwargs, e=None))
        with self.assertRaises(TypeError):
            call(**dict(kwargs, sigma=kwargs['sigma'].astype('float64')))
        with self.assertRaises(ValueError):
            get_operator(NAME, 'cuda', 'numpy_roll')

    @unittest.skipUnless(os.environ.get('EM_KERNEL_TEST_CUDA') == '1', 'requires CUDA')
    def test_cuda_stream_and_public_api(self):
        import cupy as cp
        for dtype in ('float32', 'float64'):
            case = make_case(NAME, (17, 19, 23), dtype, 13)
            case.arrays['h'].fill(0)
            case.arrays['h'][2, 0, -1, 0] = 1
            expected = cpu_reference(case.arrays, case.params)
            stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                a = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = fdtd.yee_electric_field_update_3d(**a, **case.params)
                other = get_operator(NAME, 'cuda')(**a, **case.params)
                with self.assertRaises(TypeError):
                    get_operator(NAME, 'cuda')(**case.arrays, **case.params)
            stream.synchronize()
            tol = 3e-5 if dtype == 'float32' else 2e-12
            for value in (out, other):
                np.testing.assert_allclose(cp.asnumpy(value), expected, rtol=tol, atol=tol)
                self.assertFalse(any(cp.may_share_memory(value, arr) for arr in a.values()))
            for key in a:
                np.testing.assert_array_equal(cp.asnumpy(a[key]), case.arrays[key])
