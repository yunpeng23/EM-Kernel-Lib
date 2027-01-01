"""Independent double-precision oracle and checks for drude_polarization_update."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'material.drude_polarization_update'
SEEDS = (20270130, 20270131, 20270132)
SHAPE = (2, 3, 4)


def _arrays(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    p = rng.uniform(-1.0, 1.0, (3, *shape)) * 1.0e-15
    q = rng.uniform(-8.0, 8.0, (3, *shape))
    return {
        'state': np.stack((p, q), axis=0).astype(dtype),
        'e': rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype),
        'gamma': rng.uniform(1.0e11, 1.0e13, shape).astype(dtype),
        'omega_p': rng.uniform(5.0e13, 2.0e14, shape).astype(dtype),
    }


def _params():
    return {'dt': 1.0e-16, 'eps0': 8.8541878128e-12}


def cpu_reference(arrays, params):
    """Independent vectorized float64 Drude update, cast to input dtype."""
    dtype = arrays['state'].dtype
    state = np.asarray(arrays['state'], dtype=np.float64)
    e = np.asarray(arrays['e'], dtype=np.float64)
    gamma = np.asarray(arrays['gamma'], dtype=np.float64)
    omega_p = np.asarray(arrays['omega_p'], dtype=np.float64)
    dt = float(params['dt'])
    eps0 = float(params['eps0'])
    den = 1.0 + dt * gamma
    drive = dt * eps0 * omega_p * omega_p
    out = np.empty_like(state)
    for c in range(3):
        q_new = (state[1, c] + drive * e[c]) / den
        out[1, c] = q_new
        out[0, c] = state[0, c] + dt * q_new
    return out.astype(dtype)

def physical_checks():
    """Analytic one-step Drude cases as (Case, expected) pairs."""
    eps0 = 8.8541878128e-12
    for dtype in (np.float32, np.float64):
        tag = np.dtype(dtype).name
        dt = 1.0e-16
        state = np.zeros((2, 3, 1, 1, 1), dtype=dtype)
        e = np.zeros((3, 1, 1, 1), dtype=dtype)
        e[0, 0, 0, 0] = 1.0
        gamma = np.full((1, 1, 1), 1.0e12, dtype=dtype)
        omega_p = np.full((1, 1, 1), 1.0e14, dtype=dtype)
        den = 1.0 + dt * 1.0e12
        drive = dt * eps0 * 1.0e28
        qx = drive / den
        px = dt * qx
        expected = np.zeros((2, 3, 1, 1, 1), dtype=np.float64)
        expected[0, 0, 0, 0, 0] = px
        expected[1, 0, 0, 0, 0] = qx
        yield Case('drude-hand-' + tag,
                   {'state': state.copy(), 'e': e.copy(),
                    'gamma': gamma.copy(), 'omega_p': omega_p.copy()},
                   {'dt': dt, 'eps0': eps0}), expected.astype(dtype)

        p0 = np.array([1.0e-15, 0.0, -2.0e-15])
        q0 = np.array([2.0, 0.0, -1.0])
        ev = np.array([0.5, -1.0, 0.0])
        state = np.zeros((2, 3, 1, 1, 1), dtype=dtype)
        state[0, :, 0, 0, 0] = p0.astype(dtype)
        state[1, :, 0, 0, 0] = q0.astype(dtype)
        e = np.zeros((3, 1, 1, 1), dtype=dtype)
        e[:, 0, 0, 0] = ev.astype(dtype)
        gamma = np.zeros((1, 1, 1), dtype=dtype)
        omega_p = np.full((1, 1, 1), 1.0e14, dtype=dtype)
        drive = dt * eps0 * 1.0e28
        q_new = q0 + drive * ev
        p_new = p0 + dt * q_new
        expected = np.zeros((2, 3, 1, 1, 1), dtype=np.float64)
        expected[0, :, 0, 0, 0] = p_new
        expected[1, :, 0, 0, 0] = q_new
        yield Case('drude-lossless-' + tag,
                   {'state': state.copy(), 'e': e.copy(),
                    'gamma': gamma.copy(), 'omega_p': omega_p.copy()},
                   {'dt': dt, 'eps0': eps0}), expected.astype(dtype)

        state = np.zeros((2, 3, 1, 1, 1), dtype=dtype)
        state[0, :, 0, 0, 0] = p0.astype(dtype)
        state[1, :, 0, 0, 0] = q0.astype(dtype)
        e = np.zeros((3, 1, 1, 1), dtype=dtype)
        e[:, 0, 0, 0] = ev.astype(dtype)
        gamma = np.full((1, 1, 1), 1.0e12, dtype=dtype)
        omega_p = np.zeros((1, 1, 1), dtype=dtype)
        den = 1.0 + dt * 1.0e12
        q_new = q0 / den
        p_new = p0 + dt * q_new
        expected = np.zeros((2, 3, 1, 1, 1), dtype=np.float64)
        expected[0, :, 0, 0, 0] = p_new
        expected[1, :, 0, 0, 0] = q_new
        yield Case('drude-decay-' + tag,
                   {'state': state.copy(), 'e': e.copy(),
                    'gamma': gamma.copy(), 'omega_p': omega_p.copy()},
                   {'dt': dt, 'eps0': eps0}), expected.astype(dtype)

def _assert_close(test, actual, expected, rtol=None):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    if rtol is None:
        rtol = 3e-5 if actual.dtype == np.float32 else 2e-12
    floor = 1e-36 if actual.dtype == np.float32 else 1e-30
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    error = float(np.max(diff, initial=0.0))
    scale = float(np.max(np.abs(expected.astype(np.float64)), initial=0.0))
    test.assertLessEqual(error, rtol * scale + floor,
                         'max abs error %r exceeds %r * %r + %r' %
                         (error, rtol, scale, floor))


def _unaligned_like(v):
    raw = np.empty(v.nbytes + 1, dtype=np.uint8)
    arr = raw[1:].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr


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
                for plane in range(out.shape[0]):
                    _assert_close(self, out[plane], expected[plane])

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
                    ref = cpu_reference(arrays, params)
                    _assert_close(self, out, ref)
                    for plane in range(out.shape[0]):
                        _assert_close(self, out[plane], ref[plane])
                    self.assertTrue(out.flags.c_contiguous)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_independence(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            base = _arrays((2, 3, 4), dtype, 2250)
            baseline = f(**base, **params)
            modified = {k: v.copy() for k, v in base.items()}
            modified['e'][0, 0, 1, 2] *= 2.5
            modified['gamma'][0, 1, 2] *= 1.5
            modified['omega_p'][0, 1, 2] *= 1.1
            out = f(**modified, **params)
            _assert_close(self, out, cpu_reference(modified, params))
            mask = np.ones((2, 3, 4), dtype=bool)
            mask[0, 1, 2] = False
            with self.subTest(dtype=np.dtype(dtype).name, check='spatial'):
                self.assertTrue(np.array_equal(out[..., mask], baseline[..., mask]))
            only_e = {k: v.copy() for k, v in base.items()}
            only_e['e'][0, 0, 1, 2] *= 2.5
            out_e = f(**only_e, **params)
            for lead in (0, 1):
                for c in (1, 2):
                    self.assertTrue(np.array_equal(out_e[lead, c], baseline[lead, c]))

    def test_behaviour(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        eps0 = params['eps0']
        dt = params['dt']
        for dtype in (np.float32, np.float64):
            shape = (1, 1, 1)
            p = np.zeros((2, 3, *shape), dtype=dtype)
            p[0, :, 0, 0, 0] = np.array([1.0e-15, 0.0, -1.0e-15], dtype=dtype)
            p[1, :, 0, 0, 0] = np.array([2.0, 0.0, -1.0], dtype=dtype)
            e = np.zeros((3, *shape), dtype=dtype)
            e[0] = 1.0
            gamma = np.zeros(shape, dtype=dtype)
            omega_p = np.full(shape, 1.0e14, dtype=dtype)
            drive = dt * eps0 * 1.0e28
            lossless = p
            for _ in range(5):
                lossless = f(state=lossless, e=e, gamma=gamma,
                             omega_p=omega_p, **params)
            n = 5
            q_exp = p[1].astype(np.float64) + n * drive * e.astype(np.float64)
            p_exp = (p[0].astype(np.float64) + dt * n * p[1].astype(np.float64) +
                     dt * drive * e.astype(np.float64) * n * (n + 1) / 2.0)
            exp_state = np.empty((2, 3, *shape), dtype=dtype)
            exp_state[0] = p_exp.astype(dtype)
            exp_state[1] = q_exp.astype(dtype)
            with self.subTest(dtype=np.dtype(dtype).name, check='lossless'):
                _assert_close(self, lossless, exp_state)
                _assert_close(self, lossless[0], exp_state[0])
                _assert_close(self, lossless[1], exp_state[1])
        # Steady damped Q and right-endpoint P integration.
        state = np.zeros((2, 3, 1, 1, 1), dtype=np.float64)
        e = np.zeros((3, 1, 1, 1), dtype=np.float64)
        e[0] = 1.0
        gamma = np.full((1, 1, 1), 1.0e14, dtype=np.float64)
        omega_p = np.full((1, 1, 1), 1.0e14, dtype=np.float64)
        for _ in range(3000):
            prev = state
            state = f(state=state, e=e, gamma=gamma, omega_p=omega_p,
                      dt=1.0e-16, eps0=eps0)
        q_ss = eps0 * 1.0e28 / 1.0e14
        with self.subTest(check='steady'):
            _assert_close(self, state[1, 0], np.full((1, 1, 1), q_ss))
            _assert_close(self, state[0, 0] - prev[0, 0],
                          np.full((1, 1, 1), 1.0e-16 * float(state[1, 0, 0, 0, 0])))
        # First-order convergence for gamma = 0 constant drive.
        T = 1.0e-14
        exact = 0.5 * eps0 * 1.0e28 * T * T
        errors = []
        for steps in (10, 20, 40):
            dtc = T / steps
            st = np.zeros((2, 3, 1, 1, 1), dtype=np.float64)
            ec = np.zeros((3, 1, 1, 1), dtype=np.float64)
            ec[0] = 1.0
            gc = np.zeros((1, 1, 1), dtype=np.float64)
            wc = np.full((1, 1, 1), 1.0e14, dtype=np.float64)
            for _ in range(steps):
                st = f(state=st, e=ec, gamma=gc, omega_p=wc,
                       dt=dtc, eps0=eps0)
            errors.append(abs(float(st[0, 0, 0, 0, 0]) - exact))
        self.assertLess(errors[1], 0.75 * errors[0])
        self.assertLess(errors[2], 0.75 * errors[1])
        self.assertTrue(np.isfinite(state).all())

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        arrays = _arrays(SHAPE, np.float32, 2350)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**arrays, **_params())
        _assert_close(self, out, cpu_reference(arrays, _params()))

    def test_case_builder(self):
        from emkernels.registry import get_operator
        from emkernels.test.material.case_drude_polarization_update import CASES, DTYPES, SMALL, make
        self.assertEqual(len(CASES), 3)
        self.assertEqual(len(SMALL), 3)
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL):
                case = make(shape, dtype, 719 + index, None)
                out = f(**case.arrays, **case.params)
                _assert_close(self, out, cpu_reference(case.arrays, case.params))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 3, 4), dtype, 2400)
            for dt in (params['dt'], 1, np.float64(params['dt'])):
                valid = dict(params)
                valid['dt'] = dt
                out = f(**arrays, **valid)
                ref_params = {'dt': float(dt), 'eps0': float(params['eps0'])}
                _assert_close(self, out, cpu_reference(arrays, ref_params))
            valid = dict(params)
            valid['eps0'] = np.float64(params['eps0'])
            _assert_close(self, f(**arrays, **valid),
                          cpu_reference(arrays, params))

            common_bad = (0, -0.1, np.nan, np.inf, -np.inf, True, False,
                          np.bool_(True), '0.04', 1 + 2j, None)
            bad_values = list(common_bad)
            if dtype == np.float32:
                bad_values.extend((1e-99, 1e300, -1e300))
            for scalar in ('dt', 'eps0'):
                for bad in bad_values:
                    call = dict(arrays)
                    call.update(params)
                    call[scalar] = bad
                    with self.subTest(dtype=np.dtype(dtype).name,
                                      scalar=scalar, value=bad):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**call)

            other = np.float64 if dtype == np.float32 else np.float32
            for key in ('state', 'e', 'gamma', 'omega_p'):
                value = arrays[key]
                bad_arrays = [
                    value.astype(np.int32),
                    value.astype(np.float16),
                    value.astype(np.complex64),
                    value.astype(other),
                    value[..., ::-1],
                    value[..., :0],
                    value[..., :1],
                    value[:0],
                    value[:1],
                    value[None, ...],
                    value.reshape(value.shape[0], -1),
                    value.reshape(-1),
                    _unaligned_like(value),
                ]
                for bad in bad_arrays:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=np.dtype(dtype).name, key=key,
                                      shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified, **params)

        arrays = _arrays((2, 3, 4), np.float32, 2401)
        for bad in (1.0, [1.0, 2.0], None):
            modified = dict(arrays)
            modified['state'] = bad
            with self.assertRaises((TypeError, ValueError)):
                f(**modified, **_params())
        with self.assertRaises(ValueError):
            f(**arrays, **_params(), backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, **_params(), implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        params = _params()
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3), (5, 3, 4),
                                           (17, 19, 23))):
                host = _arrays(shape, dtype, 3000 + index)
                before = {k: v.copy() for k, v in host.items()}
                expected = cpu_reference(host, params)
                stream = cp.cuda.Stream(non_blocking=True)
                explicit = None
                with stream:
                    device = {k: cp.asarray(v) for k, v in host.items()}
                    out = f(**device, **params)
                    if index == 0:
                        explicit = f_explicit(**device, **params)
                stream.synchronize()
                actual = cp.asnumpy(out)
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    _assert_close(self, actual, expected)
                    for key, value in device.items():
                        np.testing.assert_array_equal(cp.asnumpy(value),
                                                      before[key])
                        self.assertFalse(cp.may_share_memory(out, value))
                    if explicit is not None:
                        _assert_close(self, cp.asnumpy(explicit), expected)
        host = _arrays((2, 3, 4), np.float32, 3099)
        device = {k: cp.asarray(v) for k, v in host.items()}
        bad = dict(device)
        bad['e'] = device['e'][..., ::-1]
        with self.assertRaises((TypeError, ValueError)):
            f(**bad, **params)
        bad = dict(device)
        bad['state'] = device['state'].astype(np.float64)
        with self.assertRaises((TypeError, ValueError)):
            f(**bad, **params)
        invalid = dict(params)
        invalid['dt'] = 0
        with self.assertRaises((TypeError, ValueError)):
            f(**device, **invalid)


class RealShapes(unittest.TestCase):
    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_large_single(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.test.material.case_drude_polarization_update import CASES, make
        f = get_operator(OP, 'cuda')
        for i, shape in enumerate(CASES):
            case = make(shape, 'float32', SEEDS[i], None)
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            with self.subTest(shape=shape, dtype='float32'):
                _assert_close(self, got, cpu_reference(case.arrays, case.params))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_large_double(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.test.material.case_drude_polarization_update import CASES, make
        f = get_operator(OP, 'cuda')
        for i, shape in enumerate(CASES):
            case = make(shape, 'float64', SEEDS[i] + 100, None)
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            with self.subTest(shape=shape, dtype='float64'):
                _assert_close(self, got, cpu_reference(case.arrays, case.params))
