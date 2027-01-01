"""Independent double-precision CPU oracle and checks for electric CPML update."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.yee_cpml_electric_update_3d'
SHAPE = (3, 4, 5)
SPACING = (0.7, 1.1, 0.9)
DT = 0.04


def _arrays(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)

    def sample(lo, hi, prefix):
        return rng.uniform(lo, hi, (prefix, *shape)).astype(dtype)

    return {
        'e': sample(-1.0, 1.0, 3),
        'h': sample(-1.0, 1.0, 3),
        'psi_e': sample(-1.0, 1.0, 6),
        'epsilon': sample(1.0, 4.0, 3),
        'sigma': sample(0.0, 0.5, 3),
        'a_e': sample(-0.2, 0.0, 6),
        'b_e': sample(0.1, 1.0, 6),
        'kappa_e': sample(1.0, 2.0, 6),
    }


def _params():
    return {'spacing': SPACING, 'dt': DT}


def _backward(field, axis, step):
    """Float64 slice difference field(q)-field(q-prev) along one axis."""
    view = np.moveaxis(np.asarray(field, dtype=np.float64), axis, 0)
    diff = np.empty(view.shape, dtype=np.float64)
    if view.shape[0] > 1:
        np.subtract(view[1:], view[:-1], out=diff[1:], dtype=np.float64)
    np.subtract(view[0], view[-1], out=diff[0], dtype=np.float64)
    diff /= float(step)
    return np.moveaxis(diff, 0, axis)


def cpu_reference(arrays, params):
    """Independent float64 slice/difference reference, cast back to input dtype."""
    dtype = arrays['e'].dtype
    a = {key: np.asarray(value, dtype=np.float64) for key, value in arrays.items()}
    dx, dy, dz = (float(step) for step in params['spacing'])
    dt = float(params['dt'])
    hx, hy, hz = a['h']
    g = np.stack((
        _backward(hz, 1, dy),
        -_backward(hy, 2, dz),
        _backward(hx, 2, dz),
        -_backward(hz, 0, dx),
        _backward(hy, 0, dx),
        -_backward(hx, 1, dy),
    ), axis=0)
    next_psi = a['b_e'] * a['psi_e'] + a['a_e'] * g
    corrected = g / a['kappa_e'] + next_psi
    curl = np.stack((
        corrected[0] + corrected[1],
        corrected[2] + corrected[3],
        corrected[4] + corrected[5],
    ), axis=0)
    loss = a['sigma'] * (dt * 0.5)
    next_e = ((a['epsilon'] - loss) * a['e'] + dt * curl) / (a['epsilon'] + loss)
    return np.concatenate((next_e, next_psi), axis=0).astype(dtype)


def physical_checks():
    """Analytic/limit cases: no-PML relation, memory decay and hand example."""
    for dtype in (np.float32, np.float64):
        # Zero memory and no PML must reproduce the existing Yee electric update.
        shape = SHAPE
        arrays = _arrays(shape, dtype, 100)
        arrays['psi_e'].fill(0)
        arrays['a_e'].fill(0)
        arrays['b_e'].fill(0.8)  # arbitrary when psi=0
        arrays['kappa_e'].fill(1)
        params = _params()
        from emkernels.ops.fdtd.yee_electric_field_update_3d import (
            yee_electric_field_update_3d,
        )
        yee = yee_electric_field_update_3d(
            arrays['e'], arrays['h'], arrays['epsilon'], arrays['sigma'],
            params['spacing'], params['dt'],
        )
        expected = np.concatenate((
            np.asarray(yee, dtype=dtype),
            np.zeros((6, *shape), dtype=dtype),
        ), axis=0)
        yield Case(f'cpml-e-no-pml-{np.dtype(dtype).name}', arrays, params), expected

        # Constant H => all raw derivatives are zero; old memory only decays by b.
        arrays = _arrays(shape, dtype, 101)
        arrays['h'].fill(2.0)
        arrays['a_e'].fill(-0.3)
        levels = np.array([0.15, 0.35, 0.55, 0.7, 0.85, 0.95], dtype=dtype)
        arrays['b_e'][:] = levels[:, None, None, None]
        arrays['kappa_e'].fill(1.1)
        params = _params()
        a = {key: np.asarray(value, dtype=np.float64)
             for key, value in arrays.items()}
        dt = float(params['dt'])
        next_psi = a['b_e'] * a['psi_e']
        curl = np.stack((
            next_psi[0] + next_psi[1],
            next_psi[2] + next_psi[3],
            next_psi[4] + next_psi[5],
        ), axis=0)
        loss = a['sigma'] * (dt * 0.5)
        next_e = ((a['epsilon'] - loss) * a['e'] + dt * curl) / (a['epsilon'] + loss)
        expected = np.concatenate((next_e, next_psi), axis=0).astype(dtype)
        yield Case(f'cpml-e-memory-decay-{np.dtype(dtype).name}', arrays, params), expected

        # Hand-calculated example from the confirmed contract, shape (1,2,1).
        shape2 = (1, 2, 1)
        arrays = {
            'e': np.zeros((3, *shape2), dtype=dtype),
            'h': np.zeros((3, *shape2), dtype=dtype),
            'psi_e': np.zeros((6, *shape2), dtype=dtype),
            'epsilon': np.ones((3, *shape2), dtype=dtype),
            'sigma': np.zeros((3, *shape2), dtype=dtype),
            'a_e': np.full((6, *shape2), -0.5, dtype=dtype),
            'b_e': np.zeros((6, *shape2), dtype=dtype),
            'kappa_e': np.ones((6, *shape2), dtype=dtype),
        }
        arrays['h'][2, 0, 0, 0] = 1.0
        expected = np.zeros((9, *shape2), dtype=dtype)
        expected[0, 0, 0, 0] = 0.5
        expected[0, 0, 1, 0] = -0.5
        expected[3, 0, 0, 0] = -0.5
        expected[3, 0, 1, 0] = 0.5
        yield (Case(f'cpml-e-hand-{np.dtype(dtype).name}', arrays,
                    {'spacing': (1.0, 1.0, 1.0), 'dt': 1.0}), expected)


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    tol = 3e-5 if actual.dtype == np.float32 else 2e-12
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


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

    def test_physical_checks(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for case, expected in physical_checks():
            with self.subTest(case=case.name):
                out = f(**case.arrays, **case.params)
                _assert_close(self, out, expected)

    def test_shapes_and_oracle(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shapes = [(1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1),
                  (2, 3, 4), (4, 3, 2), (17, 19, 23)]
        params = _params()
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(shapes):
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    arrays = _arrays(shape, dtype, 700 + index)
                    before = {k: v.tobytes() for k, v in arrays.items()}
                    out = f(**arrays, **params)
                    _assert_close(self, out, cpu_reference(arrays, params))
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_channel_isolation(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (3, 4, 5)
        params = {'spacing': (0.8, 1.1, 0.9), 'dt': 0.1}
        for dtype in (np.float32, np.float64):
            base = _arrays(shape, dtype, 2200)
            base['h'].fill(1.25)        # constant H => all g_k are exactly zero
            base['psi_e'].fill(0)
            base['a_e'].fill(0)
            base['b_e'].fill(0.5)
            base['kappa_e'].fill(1)
            base['epsilon'].fill(1)
            base['sigma'].fill(0)
            zero_out = f(**base, **params)
            profile = np.arange(np.prod(shape), dtype=dtype).reshape(shape) + 1
            for channel in range(6):
                arrays = {k: v.copy() for k, v in base.items()}
                arrays['psi_e'][channel] = profile
                out = f(**arrays, **params)
                with self.subTest(dtype=np.dtype(dtype).name, channel=channel):
                    _assert_close(self, out, cpu_reference(arrays, params))
                    for other in range(6):
                        if other != channel:
                            self.assertTrue(np.array_equal(out[3 + other],
                                                           zero_out[3 + other]))
                    target = channel // 2
                    for component in range(3):
                        if component != target:
                            self.assertTrue(np.array_equal(out[component],
                                                           zero_out[component]))

    def test_coefficient_channel_and_axis_sensitivity(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (4, 5, 3)
        params = _params()
        axes = (1, 2, 2, 0, 0, 1)
        for dtype in (np.float32, np.float64):
            arrays = _arrays(shape, dtype, 2300)
            base = f(**arrays, **params)
            for channel, axis in enumerate(axes):
                modified = {k: v.copy() for k, v in arrays.items()}
                profile_shape = [1, 1, 1]
                profile_shape[axis] = shape[axis]
                profile = ((np.arange(shape[axis]) + 1.0) /
                           shape[axis]).reshape(profile_shape)
                modified['a_e'][channel] = (-0.1 * profile).astype(dtype)
                modified['b_e'][channel] = (0.2 + 0.5 * profile).astype(dtype)
                modified['kappa_e'][channel] = (1.0 + 0.5 * profile).astype(dtype)
                out = f(**modified, **params)
                with self.subTest(dtype=np.dtype(dtype).name, channel=channel):
                    _assert_close(self, out, cpu_reference(modified, params))
                    for other in range(6):
                        if other != channel:
                            self.assertTrue(np.array_equal(out[3 + other],
                                                           base[3 + other]))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        arrays = _arrays((2, 3, 4), np.float32, 2400)
        params = _params()
        for spacing in ([0.7, 1.1, 0.9], np.array([0.7, 1.1, 0.9])):
            out = f(**arrays, spacing=spacing, dt=0.04)
            _assert_close(self, out, cpu_reference(arrays,
                                                   {'spacing': spacing, 'dt': 0.04}))
        for bad_dt in (0, -0.1, np.nan, np.inf, -np.inf, 1e-99, True, '0.04'):
            with self.assertRaises((TypeError, ValueError)):
                f(**arrays, spacing=params['spacing'], dt=bad_dt)
        for bad_spacing in ((1, 2), (0, 1, 1), (-1, 1, 1),
                            (1, np.nan, 1), (1, np.inf, 1), (1, 2, '3')):
            with self.assertRaises((TypeError, ValueError)):
                f(**arrays, spacing=bad_spacing, dt=0.04)
        for key, value in arrays.items():
            bad32 = value.astype(np.int32)
            with self.assertRaises((TypeError, ValueError)):
                f(**{**arrays, key: bad32}, **params)
            bad64 = value.astype(np.float64)
            with self.assertRaises((TypeError, ValueError)):
                f(**{**arrays, key: bad64}, **params)
            noncontig = value[..., ::-1]
            with self.assertRaises((TypeError, ValueError)):
                f(**{**arrays, key: noncontig}, **params)
            wrong_shape = value[:1] if value.shape[0] > 1 else value[..., :0]
            with self.assertRaises((TypeError, ValueError)):
                f(**{**arrays, key: wrong_shape}, **params)
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')
        with self.assertRaises(ValueError):
            f(**arrays, **params, backend='not-a-backend')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        params = _params()
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3), (5, 3, 4),
                                           (17, 19, 23))):
                host = _arrays(shape, dtype, 3000 + index)
                before = {k: v.copy() for k, v in host.items()}
                expected = cpu_reference(host, params)
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    device = {k: cp.asarray(v) for k, v in host.items()}
                    out = f(**device, **params)
                stream.synchronize()
                actual = cp.asnumpy(out)
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    _assert_close(self, actual, expected)
                    for key, value in device.items():
                        np.testing.assert_array_equal(cp.asnumpy(value), before[key])
                        self.assertFalse(cp.may_share_memory(out, value))


class RealShapes(unittest.TestCase):
    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_large_double(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.workloads import make_case
        for i, m in enumerate((32, 64, 128)):
            case = make_case(OP, (m,)*3, 'float64', 20261230+i)
            got = get_operator(OP)(**{k:cp.asarray(v) for k,v in case.arrays.items()}, **case.params)
            np.testing.assert_allclose(got.get(), cpu_reference(case.arrays, case.params), rtol=2e-12, atol=2e-12)


class PublicEntry(unittest.TestCase):
    def test_public_binding(self):
        from emkernels import fdtd
        from emkernels.registry import registration
        self.assertIs(getattr(fdtd, OP.split('.')[1]), registration(OP).call)

    def test_non_array(self):
        from emkernels.workloads import make_case
        from emkernels.registry import get_operator
        case = make_case(OP, (2, 3, 4), 'float32', 42)
        case.arrays[next(iter(case.arrays))] = None
        with self.assertRaises(TypeError):
            get_operator(OP, 'numpy')(**case.arrays, **case.params)
