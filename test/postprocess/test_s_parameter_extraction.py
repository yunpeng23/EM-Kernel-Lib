"""Independent vectorized CPU reference, physical checks and tests for s_parameter_extraction."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels import get_operator, list_implementations, list_operators
from . import case_s_parameter_extraction as cases

OP = 'postprocess.s_parameter_extraction'
NAME = 's_parameter_extraction'



def _tol(dtype):
    return 3e-5 if np.dtype(dtype) == np.dtype('float32') else 2e-12


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(bool(np.isfinite(actual).all()))
    tol = _tol(expected.dtype)
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _unaligned_like(v):
    raw = np.empty(v.nbytes + 1, dtype=np.uint8)
    arr = raw[1:].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr


def _run_backend(backend, op):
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
    for candidate in candidates(op, device):
        validate(candidate, op, device)



def _cross_parts(ar, ai, br, bi):
    def mr(x, y):
        return ar[x] * br[y] - ai[x] * bi[y]

    def mi(x, y):
        return ar[x] * bi[y] + ai[x] * br[y]

    re = [mr(1, 2) - mr(2, 1), mr(2, 0) - mr(0, 2), mr(0, 1) - mr(1, 0)]
    im = [mi(1, 2) - mi(2, 1), mi(2, 0) - mi(0, 2), mi(0, 1) - mi(1, 0)]
    return re, im


def cpu_reference(arrays, params):
    """Independent vectorized explicit real/imag oracle; returns (2, P) of input dtype."""
    dtype = np.asarray(arrays['e']).dtype
    e = np.asarray(arrays['e'], dtype=np.float64)
    h = np.asarray(arrays['h'], dtype=np.float64)
    ein = np.asarray(arrays['e_in'], dtype=np.float64)
    hin = np.asarray(arrays['h_in'], dtype=np.float64)
    eout = np.asarray(arrays['e_out'], dtype=np.float64)
    hout = np.asarray(arrays['h_out'], dtype=np.float64)
    n = np.asarray(arrays['normal'], dtype=np.float64)
    w = np.asarray(arrays['weight'], dtype=np.float64)
    exc = int(params['exc'])

    def overlap_re_im(em, hm):
        r1, i1 = _cross_parts(e[0], e[1], hm[0], -hm[1])       # E x h_mode*
        r2, i2 = _cross_parts(em[0], -em[1], h[0], h[1])       # e_mode* x H
        re = ((r1[0] + r2[0]) * n[0] + (r1[1] + r2[1]) * n[1] + (r1[2] + r2[2]) * n[2]) * w
        im = ((i1[0] + i2[0]) * n[0] + (i1[1] + i2[1]) * n[1] + (i1[2] + i2[2]) * n[2]) * w
        return np.sum(re, axis=-1, dtype=np.float64), np.sum(im, axis=-1, dtype=np.float64)

    bre_sum, bim_sum = overlap_re_im(eout, hout)
    are_sum, aim_sum = overlap_re_im(ein, hin)
    b_re = 0.5 * bre_sum
    b_im = 0.5 * bim_sum
    a_re = -0.5 * are_sum[exc]
    a_im = -0.5 * aim_sum[exc]
    den = a_re * a_re + a_im * a_im
    out = np.empty((2, e.shape[2]), dtype=dtype)
    out[0] = (b_re * a_re + b_im * a_im) / den
    out[1] = (b_im * a_re - b_re * a_im) / den
    return np.ascontiguousarray(out, dtype=dtype)


def _expected_s(s_col, dtype):
    s = np.asarray(s_col, dtype=np.complex128)
    out = np.empty((2, s.shape[0]), dtype=dtype)
    out[0] = s.real
    out[1] = s.imag
    return np.ascontiguousarray(out)


def _synth(name, a_vals, b_vals, exc, dtype, m=17, seed=123, weights=None):
    """Synthesize port fields E = a_q e_in + b_q e_out, H = a_q h_in + b_q h_out.

    Planar modes on n = z: e_in = e_out = x, h_out = (1/W_p) y, h_in = -(1/W_p) y,
    with W_p = sum_m w_{p,m}, satisfy normalization and biorthogonality exactly.
    """
    dt = np.dtype(dtype)
    a = np.asarray(a_vals, dtype=np.complex128)
    b = np.asarray(b_vals, dtype=np.complex128)
    p = a.shape[0]
    if weights is None:
        rng = np.random.default_rng(seed)
        w64 = rng.uniform(0.2, 1.5, (p, m))
    else:
        w64 = np.asarray(weights, dtype=np.float64)
    w_sum = np.sum(w64, axis=1)

    e = np.zeros((2, 3, p, m), dtype=dt)
    h = np.zeros((2, 3, p, m), dtype=dt)
    ex = a + b
    hy = (b - a) / w_sum
    e[0, 0] = ex.real[:, None]
    e[1, 0] = ex.imag[:, None]
    h[0, 1] = hy.real[:, None]
    h[1, 1] = hy.imag[:, None]

    normal = np.zeros((3, p, m), dtype=dt)
    normal[2] = 1.0
    e_in = np.zeros((2, 3, p, m), dtype=dt)
    e_in[0, 0] = 1.0
    e_out = e_in.copy()
    h_out = np.zeros((2, 3, p, m), dtype=dt)
    h_out[0, 1] = (1.0 / w_sum)[:, None]
    h_in = -h_out

    arrays = {
        'e': np.ascontiguousarray(e),
        'h': np.ascontiguousarray(h),
        'normal': np.ascontiguousarray(normal),
        'weight': np.ascontiguousarray(w64, dtype=dt),
        'e_in': np.ascontiguousarray(e_in),
        'h_in': np.ascontiguousarray(h_in),
        'e_out': np.ascontiguousarray(e_out),
        'h_out': np.ascontiguousarray(h_out),
    }
    return Case(name, arrays, {'exc': int(exc)})


def physical_checks():
    """Hand value, reciprocal lossless S matrix, complex phase/amplitude and linearity checks."""
    for dt_name, dt in (('float64', np.float64), ('float32', np.float32)):
        # 1. Task-book hand example: a = 1, b = 2i -> S = 2i (locks 1/2, signs, conjugation).
        yield _synth('hand-2i-' + dt_name, [1.0], [2j], 0, dt, m=1), _expected_s([2j], dt)

        # 2. Reciprocal lossless 2-port S matrix; recover both columns independently.
        s_mat = np.array([[0.6j, 0.8], [0.8, 0.6j]], dtype=np.complex128)
        for exc in (0, 1):
            a_vals = [0.0, 0.0]
            a_vals[exc] = 1.0
            b_vals = [a_vals[exc] * s_mat[q, exc] for q in range(2)]
            yield _synth('lossless-reciprocal-exc%d-' % exc + dt_name, a_vals, b_vals, exc, dt), _expected_s(s_mat[:, exc], dt)

        # 3. Non-unit complex excitation a_exc and asymmetric 3-port target column.
        s_col = np.array([0.35 - 0.2j, -0.15 + 0.45j, 0.5j])
        a_exc = 1.3 - 0.4j
        b_vals = a_exc * s_col
        yield _synth('complex-excitation-3port-' + dt_name, [0j, a_exc, 0j], b_vals, 1, dt), _expected_s(s_col, dt)

        # 4. Pure incoming wave with b_exc = 0 gives zero reflection and zero cross column when isolated.
        yield _synth('pure-incoming-' + dt_name, [1.2 + 0.3j], [0j], 0, dt, m=9), _expected_s([0j], dt)

        # 5. Zero-weight padded samples must not affect the result.
        base = _synth('zero-pad-base-' + dt_name, [0, 1.0], [0.0, 0.7j], 1, dt, m=13)
        pad_m = 7
        rng = np.random.default_rng(808)
        extra_e = rng.standard_normal((3, 2, pad_m)) + 1j * rng.standard_normal((3, 2, pad_m))
        extra_h = rng.standard_normal((3, 2, pad_m)) + 1j * rng.standard_normal((3, 2, pad_m))
        pad = {k: v.copy() for k, v in base.arrays.items()}
        pe = np.zeros((2, 3, 2, pad_m), dtype=dt)
        ph = np.zeros((2, 3, 2, pad_m), dtype=dt)
        pe[0], pe[1] = extra_e.real, extra_e.imag
        ph[0], ph[1] = extra_h.real, extra_h.imag
        pad['e'] = np.ascontiguousarray(np.concatenate([pad['e'], pe], axis=-1))
        pad['h'] = np.ascontiguousarray(np.concatenate([pad['h'], ph], axis=-1))
        normal_pad = np.zeros((3, 2, pad_m), dtype=dt)
        normal_pad[2] = 1.0
        pad['normal'] = np.ascontiguousarray(np.concatenate([pad['normal'], normal_pad], axis=-1))
        pad['weight'] = np.ascontiguousarray(np.concatenate([pad['weight'], np.zeros((2, pad_m), dtype=dt)], axis=-1))
        modal_pad = np.zeros((2, 3, 2, pad_m), dtype=dt)
        for key in ('e_in', 'h_in', 'e_out', 'h_out'):
            pad[key] = np.ascontiguousarray(np.concatenate([pad[key], modal_pad], axis=-1))
        yield Case('zero-weight-padding-' + dt_name, pad, dict(base.params)), _expected_s([0.0, 0.7j], dt)

        # 6. Common positive scaling of all modal arrays cancels in b_q / a_exc.
        scaled = {k: (v * np.array(2.5, dtype=dt) if k in ('e_in', 'h_in', 'e_out', 'h_out') else v.copy()).astype(dt)
                  for k, v in base.arrays.items()}
        yield Case('modal-scale-invariance-' + dt_name, scaled, dict(base.params)), _expected_s([0.0, 0.7j], dt)


def _bad_inputs(base, exc_default):
    p = base['e'].shape[2]
    m = base['e'].shape[3]

    def clone(**changes):
        arrays = {k: np.array(v, copy=True) for k, v in base.items()}
        arrays.update(changes)
        return arrays, exc_default

    return [
        clone(e=base['e'].astype(np.complex64)),
        clone(h=base['h'].astype(np.float64 if base['e'].dtype == np.float32 else np.float32)),
        clone(e=base['e'][:, :, :, :0]),
        clone(normal=base['normal'][:-1]),
        clone(weight=base['weight'].reshape(p * m)),
        clone(e_in=base['e_in'][0]),
        clone(e_out=base['e_out'][::-1]),
        clone(e=base['e'][..., ::-1]),
        clone(normal=_unaligned_like(base['normal'])),
        clone(weight=[1.0] * (p * m)),
    ] + [
        ({k: v.copy() for k, v in base.items()}, bad_exc)
        for bad_exc in (True, False, 0.0, 1.0, '0', None, -1, p, p + 3)
    ]


class SParameterExtractionTest(unittest.TestCase):
    def test_metadata(self):
        self.assertEqual(len(cases.CASES), 3)
        self.assertEqual(len(cases.SMALL), 3)
        self.assertEqual(cases.DTYPES, ('float32', 'float64'))
        json.dumps(cases.PARAMS)
        for shape in cases.SMALL + cases.CASES:
            p = cases.PARAMS['exc']
            self.assertTrue(0 <= p < shape[0])
        self.assertIn(OP, list_operators('postprocess'))
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))

    def test_numpy_validation_framework(self):
        _run_backend('numpy', OP)

    def test_physical_checks_numpy(self):
        fn = get_operator(OP, 'numpy')
        count = 0
        for case, expected in physical_checks():
            count += 1
            before = {k: v.copy() for k, v in case.arrays.items()}
            out = fn(**case.arrays, **case.params)
            _assert_close(self, out, expected)
            self.assertEqual(out.shape, (2, case.arrays['e'].shape[2]))
            ref = cpu_reference(case.arrays, case.params)
            _assert_close(self, ref, expected)
            for k, v in case.arrays.items():
                np.testing.assert_array_equal(v, before[k])
                self.assertFalse(np.shares_memory(out, v))
        self.assertGreaterEqual(count, 8)

    def test_shapes_numpy(self):
        from emkernels import postprocess
        for i, shape in enumerate(list(cases.SMALL) + list(cases.CASES)):
            for dt_name in cases.DTYPES:
                for exc in sorted({0, shape[0] - 1}):
                    params = {'exc': exc}
                    case = cases.make(shape, dt_name, 20270101 + i, params)
                    expected = cpu_reference(case.arrays, case.params)
                    for call in (get_operator(OP, 'numpy'), get_operator(OP, 'numpy', 'numpy_roll'), postprocess.s_parameter_extraction):
                        out = call(**case.arrays, **case.params)
                        self.assertEqual(out.shape, (2, shape[0]))
                        self.assertIsInstance(out, np.ndarray)
                        _assert_close(self, out, expected)

    def test_mode_normalization_of_make(self):
        for dt_name in cases.DTYPES:
            case = cases.make((3, 65), dt_name, 4242, {'exc': 2})
            a = {k: case.arrays[k].astype(np.float64) for k in case.arrays}
            # Outgoing normalization Re sum w (e_out x h_out*) . n = +1.
            eout = a['e_out'][0] + 1j * a['e_out'][1]
            hout = a['h_out'][0] + 1j * a['h_out'][1]
            cross = np.cross(eout, np.conj(hout), axis=0)
            n = a['normal']
            pw_out = np.sum(np.sum(cross.real * n, axis=0) * a['weight'], axis=-1)
            ein = a['e_in'][0] + 1j * a['e_in'][1]
            hin = a['h_in'][0] + 1j * a['h_in'][1]
            cross_in = np.cross(ein, np.conj(hin), axis=0)
            pw_in = np.sum(np.sum(cross_in.real * n, axis=0) * a['weight'], axis=-1)
            for value in pw_out:
                self.assertAlmostEqual(float(value), 1.0, places=5)
            for value in pw_in:
                self.assertAlmostEqual(float(value), -1.0, places=5)

    def test_contract_numpy(self):
        case = cases.make((3, 32), 'float32', 19, {'exc': 1})
        fn = get_operator(OP, 'numpy')
        for arrays, exc_val in _bad_inputs(case.arrays, case.params['exc']):
            with self.assertRaises((TypeError, ValueError)):
                fn(**arrays, exc=exc_val)
        with self.assertRaises((TypeError, ValueError)):
            fn(**case.arrays, **case.params, backend='missing')
        with self.assertRaises((TypeError, ValueError)):
            fn(**case.arrays, **case.params, implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_validation_framework(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            _run_backend('cuda', OP)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_precision_physical_and_contract(self):
        import cupy as cp
        from emkernels import postprocess
        stream = cp.cuda.Stream(non_blocking=True)
        for case, expected in physical_checks():
            with stream:
                arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = get_operator(OP, 'cuda')(**arrays, **case.params)
            stream.synchronize()
            _assert_close(self, cp.asnumpy(out), expected)

        for i, shape in enumerate(list(cases.SMALL) + list(cases.CASES)):
            for dt_name in cases.DTYPES:
                exc = shape[0] - 1
                case = cases.make(shape, dt_name, 20270301 + i, {'exc': exc})
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    outputs = [
                        get_operator(OP, 'cuda')(**arrays, **case.params),
                        get_operator(OP, 'cuda', 'cuda_b256')(**arrays, exc=exc),
                        postprocess.s_parameter_extraction(**arrays, exc=exc, backend='cuda', implementation='cuda_b256'),
                    ]
                stream.synchronize()
                for out in outputs:
                    self.assertIsInstance(out, cp.ndarray)
                    self.assertEqual(out.shape, (2, shape[0]))
                    self.assertEqual(out.dtype, cp.dtype(dt_name))
                    self.assertTrue(out.flags.c_contiguous)
                    for value in arrays.values():
                        self.assertFalse(cp.may_share_memory(out, value))
                    _assert_close(self, cp.asnumpy(out), expected)
                for key, value in case.arrays.items():
                    np.testing.assert_array_equal(value, before[key])

        case = cases.make((3, 32), 'float32', 19, {'exc': 1})
        base = {k: cp.asarray(v) for k, v in case.arrays.items()}
        fn = get_operator(OP, 'cuda')
        bad_arrays = [
            dict(base, e=base['e'].astype(cp.complex64)),
            dict(base, h=base['h'].astype(cp.float64)),
            dict(base, normal=base['normal'][:-1]),
            dict(base, weight=base['weight'][:-1]),
            dict(base, e=base['e'][::-1]),
            dict(base, e_in=base['e_in'][0]),
            dict(base, e_out=case.arrays['e_out']),
        ]
        for bad in bad_arrays:
            with self.assertRaises((TypeError, ValueError)):
                fn(**bad, exc=1)
        for bad_exc in (True, False, 0.0, 1.0, '1', None, -1, 3):
            with self.assertRaises((TypeError, ValueError)):
                fn(**base, exc=bad_exc)
        with self.assertRaises((TypeError, ValueError)):
            get_operator(OP, 'cuda', 'numpy_roll')(**base, exc=1)


if __name__ == '__main__':
    unittest.main()
