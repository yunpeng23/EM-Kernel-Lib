"""Independent double-precision oracle and checks for debye_polarization_update."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'material.debye_polarization_update'
SEEDS = (20270120, 20270121, 20270122)
SHAPE = (2, 3, 4)


def _arrays(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    return {
        'state': (rng.uniform(-1.0, 1.0, (3, *shape)) * 1.0e-12).astype(dtype),
        'e': rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype),
        'tau': rng.uniform(1.0e-11, 1.0e-10, shape).astype(dtype),
        'delta_eps': rng.uniform(0.0, 4.0, shape).astype(dtype),
    }


def _params():
    return {'dt': 1.0e-12, 'eps0': 8.8541878128e-12}


def cpu_reference(arrays, params):
    """Independent vectorized float64 Debye update, cast to input dtype."""
    dtype = arrays['state'].dtype
    state = np.asarray(arrays['state'], dtype=np.float64)
    e = np.asarray(arrays['e'], dtype=np.float64)
    tau = np.asarray(arrays['tau'], dtype=np.float64)
    delta_eps = np.asarray(arrays['delta_eps'], dtype=np.float64)
    dt = float(params['dt'])
    eps0 = float(params['eps0'])
    h = dt / tau
    out = np.empty_like(state)
    for c in range(3):
        out[c] = (state[c] + h * eps0 * delta_eps * e[c]) / (1.0 + h)
    return out.astype(dtype)

def physical_checks():
    """Analytic one-step Debye cases as (Case, expected) pairs."""
    eps0 = 8.8541878128e-12
    for dtype in (np.float32, np.float64):
        tag = np.dtype(dtype).name
        dt = 1.0e-12
        state = np.zeros((3, 1, 1, 1), dtype=dtype)
        e = np.zeros((3, 1, 1, 1), dtype=dtype)
        e[0, 0, 0, 0] = 1.0
        tau = np.full((1, 1, 1), 1.0e-11, dtype=dtype)
        de = np.full((1, 1, 1), 2.0, dtype=dtype)
        expected = np.zeros((3, 1, 1, 1), dtype=np.float64)
        expected[0, 0, 0, 0] = (0.1 * 2.0 / 1.1) * eps0
        yield Case('debye-hand-' + tag,
                   {'state': state.copy(), 'e': e.copy(),
                    'tau': tau.copy(), 'delta_eps': de.copy()},
                   {'dt': dt, 'eps0': eps0}), expected.astype(dtype)

        state = np.array([1.0e-12, -2.0e-12, 0.5e-12]).reshape(3, 1, 1, 1)
        state = state.astype(dtype)
        e = np.zeros((3, 1, 1, 1), dtype=dtype)
        e[0] = 1.0
        tau = np.full((1, 1, 1), 4.0e-12, dtype=dtype)
        de = np.zeros((1, 1, 1), dtype=dtype)
        expected = state.astype(np.float64) / 1.25
        yield Case('debye-decay-' + tag,
                   {'state': state.copy(), 'e': e.copy(),
                    'tau': tau.copy(), 'delta_eps': de.copy()},
                   {'dt': dt, 'eps0': eps0}), expected.astype(dtype)

        state = np.zeros((3, 1, 1, 1), dtype=dtype)
        e = np.zeros((3, 1, 1, 1), dtype=dtype)
        e[0] = -1.0
        tau = np.full((1, 1, 1), 1.0e-11, dtype=dtype)
        de = np.full((1, 1, 1), 2.0, dtype=dtype)
        expected = np.zeros((3, 1, 1, 1), dtype=np.float64)
        expected[0, 0, 0, 0] = -(0.1 * 2.0 / 1.1) * eps0
        yield Case('debye-reversed-' + tag,
                   {'state': state.copy(), 'e': e.copy(),
                    'tau': tau.copy(), 'delta_eps': de.copy()},
                   {'dt': dt, 'eps0': eps0}), expected.astype(dtype)

        tau = np.array([[[1.0e-11, 4.0e-12]]], dtype=dtype)
        de = np.array([[[2.0, 0.0]]], dtype=dtype)
        state = np.zeros((3, 1, 1, 2), dtype=dtype)
        state[:, 0, 0, 0] = np.array([1.0e-12, 0.0, -1.0e-12], dtype=dtype)
        state[:, 0, 0, 1] = np.array([0.0, 2.0e-12, 0.0], dtype=dtype)
        e = np.zeros((3, 1, 1, 2), dtype=dtype)
        e[0, 0, 0, 0] = 1.0
        e[1, 0, 0, 0] = -1.0
        expected = np.empty((3, 1, 1, 2), dtype=np.float64)
        h0 = dt / 1.0e-11
        h1 = dt / 4.0e-12
        expected[:, 0, 0, 0] = (
            (state[:, 0, 0, 0].astype(np.float64) +
             h0 * eps0 * 2.0 * e[:, 0, 0, 0].astype(np.float64)) /
            (1.0 + h0))
        expected[:, 0, 0, 1] = state[:, 0, 0, 1].astype(np.float64) / (1.0 + h1)
        yield Case('debye-spatial-' + tag,
                   {'state': state.copy(), 'e': e.copy(),
                    'tau': tau.copy(), 'delta_eps': de.copy()},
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

    def test_independence_and_limits(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            base = _arrays((2, 3, 4), dtype, 2250)
            baseline = f(**base, **params)
            modified = {k: v.copy() for k, v in base.items()}
            modified['e'][0, 0, 1, 2] *= 2.5
            modified['tau'][0, 1, 2] *= 1.5
            modified['delta_eps'][0, 1, 2] += 1.0
            out = f(**modified, **params)
            _assert_close(self, out, cpu_reference(modified, params))
            mask = np.ones((2, 3, 4), dtype=bool)
            mask[0, 1, 2] = False
            with self.subTest(dtype=np.dtype(dtype).name, check='spatial'):
                self.assertTrue(np.array_equal(out[:, mask], baseline[:, mask]))
            only_e = {k: v.copy() for k, v in base.items()}
            only_e['e'][0, 0, 1, 2] *= 2.5
            out_e = f(**only_e, **params)
            for c in (1, 2):
                self.assertTrue(np.array_equal(out_e[c], baseline[c]))
            eps0 = params['eps0']
            shape = (1, 1, 1)
            p = np.zeros((3, *shape), dtype=dtype)
            e = np.zeros((3, *shape), dtype=dtype)
            e[0] = 1.0
            tau = np.full(shape, 1.0e-11, dtype=dtype)
            de = np.full(shape, 2.0, dtype=dtype)
            for _ in range(300):
                p = f(state=p, e=e, tau=tau, delta_eps=de, **params)
            expected = np.zeros((3, *shape), dtype=dtype)
            expected[0] = 2.0 * eps0
            _assert_close(self, p, expected)
        eps0 = 8.8541878128e-12
        tau = 1.0e-11
        de = 2.0
        e0 = 1.0
        T = 5.0e-11
        exact = eps0 * de * e0 * (1.0 - np.exp(-T / tau))
        errors = []
        for steps in (10, 20, 40):
            dt = T / steps
            p = np.zeros((3, 1, 1, 1), dtype=np.float64)
            e = np.zeros((3, 1, 1, 1), dtype=np.float64)
            e[0] = e0
            tau_arr = np.full((1, 1, 1), tau, dtype=np.float64)
            de_arr = np.full((1, 1, 1), de, dtype=np.float64)
            for _ in range(steps):
                p = f(state=p, e=e, tau=tau_arr, delta_eps=de_arr,
                      dt=dt, eps0=eps0)
            errors.append(abs(float(p[0, 0, 0, 0]) - exact))
        self.assertLess(errors[1], 0.75 * errors[0])
        self.assertLess(errors[2], 0.75 * errors[1])

    def test_behaviour(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        params = _params()
        for dtype in (np.float32, np.float64):
            shape = (2, 2, 2)
            p0 = _arrays(shape, dtype, 2600)['state']
            e = np.zeros((3, *shape), dtype=dtype)
            tau = np.full(shape, 4.0e-12, dtype=dtype)
            de = np.zeros(shape, dtype=dtype)
            p = p0
            for _ in range(10):
                p = f(state=p, e=e, tau=tau, delta_eps=de, **params)
            expected = (p0.astype(np.float64) / (1.25 ** 10)).astype(dtype)
            with self.subTest(dtype=np.dtype(dtype).name, check='decay'):
                _assert_close(self, p, expected)
            self.assertTrue(np.isfinite(p).all())

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        arrays = _arrays(SHAPE, np.float32, 2350)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**arrays, **_params())
        _assert_close(self, out, cpu_reference(arrays, _params()))

    def test_case_builder(self):
        from emkernels.registry import get_operator
        from emkernels.test.material.case_debye_polarization_update import CASES, DTYPES, SMALL, make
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
            for key in ('state', 'e', 'tau', 'delta_eps'):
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
        from emkernels.test.material.case_debye_polarization_update import CASES, make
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
        from emkernels.test.material.case_debye_polarization_update import CASES, make
        f = get_operator(OP, 'cuda')
        for i, shape in enumerate(CASES):
            case = make(shape, 'float64', SEEDS[i] + 100, None)
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            with self.subTest(shape=shape, dtype='float64'):
                _assert_close(self, got, cpu_reference(case.arrays, case.params))
