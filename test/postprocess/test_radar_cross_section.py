"""Independent reference, physical checks and API tests for radar_cross_section."""
import json
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_radar_cross_section import CASES, DTYPES, PARAMS, SMALL, make

OP = 'postprocess.radar_cross_section'


def _split_field(z, dtype):
    z = np.asarray(z, dtype=np.complex128)
    return np.ascontiguousarray(np.stack((z.real, z.imag), axis=0).astype(dtype))


def cpu_reference(arrays, params):
    """Independent float64 vectorized oracle cast to float32/float64 output."""
    e_inf = np.asarray(arrays['e_inf'], dtype=np.float64)
    real_dtype = np.float32 if np.dtype(arrays['e_inf'].dtype) == np.dtype('float32') else np.float64
    inc = float(params['e_inc'])
    power = ((e_inf[0, 0] ** 2 + e_inf[1, 0] ** 2) +
             (e_inf[0, 1] ** 2 + e_inf[1, 1] ** 2))
    sigma = 4.0 * np.pi * power / (inc * inc)
    return np.ascontiguousarray(sigma, dtype=real_dtype)


def physical_checks():
    """Analytic RCS scaling, phase, conjugation and dipole pattern cases."""
    for dtype in DTYPES:
        dt = np.dtype(dtype)
        tag = dt.name

        # 1. Task book hand example: E_theta=1, e_inc=2 -> sigma = pi m^2.
        e_inf = _split_field(np.array([[1.0 + 0j], [0.0 + 0j]]), dt)
        yield (Case('rcs-hand-pi-' + tag, {'e_inf': e_inf}, {'e_inc': 2.0}),
               np.array([np.pi], dtype=dt))

        # 2. E_theta=1, E_phi=i -> sigma = 2*pi m^2.
        e_inf = _split_field(np.array([[1.0 + 0j], [0.0 + 1j]]), dt)
        yield (Case('rcs-hand-2pi-' + tag, {'e_inf': e_inf}, {'e_inc': 2.0}),
               np.array([2.0 * np.pi], dtype=dt))

        # 3. Phase rotation and complex conjugation leave RCS unchanged.
        base = np.array([[1.3 - 0.7j, -2.1 + 0.4j, 0.5 + 1.1j],
                         [-0.4 + 2.1j, 1.2 - 0.9j, -0.8 - 0.3j]])
        rot = np.exp(1j * 0.731)
        e_rot = _split_field(base * rot, dt)
        b64 = base.astype(np.complex128)
        sigma64 = 4.0 * np.pi * ((np.abs(b64[0]) ** 2 + np.abs(b64[1]) ** 2) / 9.0)
        yield (Case('rcs-phase-invariance-' + tag, {'e_inf': e_rot}, {'e_inc': 3.0}),
               sigma64.astype(dt))

        e_conj = _split_field(base.conj(), dt)
        yield (Case('rcs-conjugate-invariance-' + tag, {'e_inf': e_conj}, {'e_inc': 3.0}),
               sigma64.astype(dt))

        # 4. No coherent cross term: real-only fields have cross-free |E|^2 sum.
        e_real = _split_field(np.array([[3.0 + 0j, -1.5 + 0j],
                                        [4.0 + 0j, 0.5 + 0j]]), dt)
        s_exp = 4.0 * np.pi * np.array([9.0 + 16.0, 2.25 + 0.25]) / (2.5 * 2.5)
        yield (Case('rcs-power-sum-' + tag, {'e_inf': e_real}, {'e_inc': 2.5}),
               s_exp.astype(dt))

        # 5. Short-dipole sin(theta) pattern with exact zeros at poles.
        th = np.array([0.0, 0.35, np.pi / 2.0, 2.2, np.pi])
        coeff = np.complex128(1.7 - 0.6j)
        e_dip = np.zeros((2, th.size), dtype=np.complex128)
        e_dip[0] = coeff * np.sin(th)
        amp2 = (coeff.real ** 2 + coeff.imag ** 2)
        s_dip = 4.0 * np.pi * amp2 * (np.sin(th) ** 2) / 4.0
        yield (Case('rcs-dipole-pattern-' + tag,
                    {'e_inf': _split_field(e_dip, dt)}, {'e_inc': 2.0}),
               s_dip.astype(dt))

        # 6. Zero far field yields exact zero RCS.
        yield (Case('rcs-zero-field-' + tag,
                    {'e_inf': np.zeros((2, 2, 5), dtype=dt)}, {'e_inc': 1.25}),
               np.zeros(5, dtype=dt))


def _tol(dtype):
    return 3e-5 if np.dtype(dtype) == np.dtype('float32') else 2e-12


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    tol = _tol(expected.dtype)
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _unaligned_like(value):
    raw = np.empty(value.nbytes + value.itemsize, dtype=np.uint8)
    arr = raw[1:1 + value.nbytes].view(value.dtype).reshape(value.shape)
    arr[...] = value
    return arr


def _run_validation(test, backend):
    from emkernels.registry.candidates import candidates
    from emkernels.test.validation import validate

    class Adapter:
        name = backend
        xp = np

        def prepare(self, arrays):
            return {k: self.xp.asarray(v) for k, v in arrays.items()}

        def to_host(self, value):
            return value if self.xp is np else value.get()

        def sync(self):
            if self.xp is not np:
                self.xp.cuda.get_current_stream().synchronize()

    device = Adapter()
    if backend == 'cuda':
        import cupy as cp
        device.xp = cp
    for candidate in candidates(OP, device):
        validate(candidate, OP, device)


class OperatorTest(unittest.TestCase):
    def test_numpy(self):
        _run_validation(self, 'numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            _run_validation(self, 'cuda')

    def test_case_builder(self):
        self.assertEqual(len(CASES), 3)
        self.assertEqual(len(SMALL), 3)
        json.dumps(PARAMS)
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL):
                case = make(shape, dtype, 719 + index, PARAMS)
                self.assertIsInstance(case, Case)
                self.assertEqual(tuple(case.arrays), ('e_inf',))
                self.assertEqual(case.arrays['e_inf'].shape, (2, 2, shape[0]))
                self.assertEqual(case.arrays['e_inf'].dtype, np.dtype(dtype))
                self.assertTrue(case.arrays['e_inf'].flags.c_contiguous)
                self.assertTrue(np.isfinite(case.arrays['e_inf']).all())

    def test_numpy_reference_and_physical(self):
        f = get_operator(OP, 'numpy')
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL + [(1,), (63,), (1025,)]):
                case = make(shape, dtype, 900 + index, PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                out_dtype = np.dtype(dtype)
                self.assertEqual(expected.dtype, out_dtype)
                _assert_close(self, f(**case.arrays, **case.params), expected)
        for case, expected in physical_checks():
            out = f(**case.arrays, **case.params)
            _assert_close(self, out, expected)

    def test_numpy_large_cases(self):
        f = get_operator(OP, 'numpy')
        for index, shape in enumerate(CASES):
            for dtype in DTYPES:
                case = make(shape, dtype, 20270101 + index, PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                _assert_close(self, f(**case.arrays, **case.params), expected)

    def test_scaling_identities(self):
        f = get_operator(OP, 'numpy')
        for dtype, tol in (('float32', 3e-5), ('float64', 2e-12)):
            case = make((19,), dtype, 4242, PARAMS)
            base = f(**case.arrays, **case.params).astype(np.float64)
            # Doubling e_inc quarters RCS.
            p2 = dict(case.params)
            p2['e_inc'] = 2.0 * p2['e_inc']
            np.testing.assert_allclose(f(e_inf=case.arrays['e_inf'], **p2),
                                       0.25 * base, rtol=tol, atol=tol)
            # Scaling field by complex alpha scales RCS by |alpha|^2.
            scalar = np.dtype(dtype)
            a = scalar.type(0.6)
            b = scalar.type(-0.8)
            e_inf = case.arrays['e_inf']
            scaled_re = (a * e_inf[0] - b * e_inf[1]).astype(dtype)
            scaled_im = (a * e_inf[1] + b * e_inf[0]).astype(dtype)
            scaled = np.ascontiguousarray(np.stack((scaled_re, scaled_im), axis=0))
            exp2 = (abs(0.6 - 0.8j) ** 2) * base
            np.testing.assert_allclose(f(e_inf=scaled, **case.params),
                                       exp2, rtol=tol, atol=tol)
            # Concatenating directions concatenates output without cross effects.
            cat = np.ascontiguousarray(np.concatenate(
                (case.arrays['e_inf'], case.arrays['e_inf']), axis=-1))
            out_cat = f(e_inf=cat, **case.params)
            np.testing.assert_allclose(out_cat, np.concatenate((base, base)),
                                       rtol=tol, atol=tol)

    def test_contract(self):
        f = get_operator(OP, 'numpy')
        case = make((17,), 'float32', 77, PARAMS)
        a, p = case.arrays, case.params
        for bad in (0, -2.0, np.nan, np.inf, -np.inf, True, False, np.bool_(False),
                    '2.0', 2.0j, None, 1e-99, 1e300):
            bad_p = {'e_inc': bad}
            with self.subTest(value=bad):
                with self.assertRaises((TypeError, ValueError)):
                    f(**a, **bad_p)
        x = a['e_inf']
        wide = {"e_inf": x.astype(np.float64)}
        np.testing.assert_allclose(f(**wide, **p), cpu_reference(wide, p), rtol=2e-12, atol=2e-12)
        bad_list = [
            x.astype(np.complex64), x.astype(np.complex128),
            x[..., ::-1], x[:, :, ::2], x[..., :0], x[:1], x[:, :1],
            x[None, ...], x.reshape(1, 2, -1), _unaligned_like(x),
            [1.0, 2.0],
        ]
        for bad in bad_list:
            with self.subTest(shape=np.shape(bad), dtype=getattr(bad, 'dtype', None)):
                with self.assertRaises((TypeError, ValueError)):
                    f(e_inf=bad, **p)
        with self.assertRaises(ValueError):
            f(**a, **p, backend='bogus')
        with self.assertRaises(ValueError):
            f(**a, **p, implementation='bogus')
        with self.assertRaises(ValueError):
            f(**a, **p, implementation='cuda_b256')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_precisions_and_stream(self):
        import cupy as cp
        f_default = get_operator(OP, 'cuda', 'default')
        f_b256 = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL + [(513,), (4097,)]):
                case = make(shape, dtype, 6000 + index, PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    dev = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    before = dev['e_inf'].copy()
                    out1 = f_default(**dev, **case.params)
                    out2 = f_b256(**dev, **case.params)
                stream.synchronize()
                _assert_close(self, cp.asnumpy(out1), expected)
                _assert_close(self, cp.asnumpy(out2), expected)
                self.assertFalse(cp.may_share_memory(out1, dev['e_inf']))
                np.testing.assert_array_equal(cp.asnumpy(dev['e_inf']), cp.asnumpy(before))
            for case, expected in physical_checks():
                if case.arrays['e_inf'].dtype != np.dtype(dtype):
                    continue
                dev = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = f_default(**dev, **case.params)
                _assert_close(self, cp.asnumpy(out), expected)
        host = make((17,), 'float32', 99, PARAMS)
        dev = cp.asarray(host.arrays['e_inf'])
        fc = get_operator(OP, 'cuda')
        with self.assertRaises((TypeError, ValueError)):
            fc(e_inf=host.arrays['e_inf'], e_inc=host.params['e_inc'])
        with self.assertRaises(ValueError):
            fc(e_inf=dev, e_inc=host.params['e_inc'], implementation='numpy_roll')
        with self.assertRaises((TypeError, ValueError)):
            fc(e_inf=dev, e_inc=0.0)


if __name__ == '__main__':
    unittest.main()
