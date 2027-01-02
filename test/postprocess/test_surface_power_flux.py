"""Independent vectorized CPU reference, physical checks and tests for surface_power_flux."""
import json
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels import get_operator, list_implementations, list_operators
from . import case_surface_power_flux as cases

OP = 'postprocess.surface_power_flux'
NAME = 'surface_power_flux'
PARAMS = cases.PARAMS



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



def cpu_reference(arrays, params):
    """Independent vectorized complex128 oracle returning 0-d array of input dtype."""
    dtype = np.asarray(arrays['e']).dtype
    e = np.asarray(arrays['e'], dtype=np.float64)
    h = np.asarray(arrays['h'], dtype=np.float64)
    n = np.asarray(arrays['normal'], dtype=np.float64)
    w = np.asarray(arrays['weight'], dtype=np.float64)
    ev = e[0] + 1j * e[1]
    hv = h[0] + 1j * h[1]
    cross = np.cross(ev, np.conj(hv), axis=0)
    density = cross[0].real * n[0] + cross[1].real * n[1] + cross[2].real * n[2]
    value = 0.5 * np.sum(w * density, dtype=np.float64)
    return np.asarray(value, dtype=dtype)


def _field_case(name, ef, hf, normals, weights, dtype):
    dt = np.dtype(dtype)
    m = weights.shape[0]
    e = np.zeros((2, 3, m), dtype=dt)
    h = np.zeros((2, 3, m), dtype=dt)
    e[0] = ef.real
    e[1] = ef.imag
    h[0] = hf.real
    h[1] = hf.imag
    arrays = {
        'e': np.ascontiguousarray(e),
        'h': np.ascontiguousarray(h),
        'normal': np.ascontiguousarray(normals, dtype=dt),
        'weight': np.ascontiguousarray(weights, dtype=dt),
    }
    return Case(name, arrays, {})


def physical_checks():
    """Analytic plane-wave, normal-sign, reactive and cancellation certificates."""
    for dt_name, dt in (('float64', np.float64), ('float32', np.float32)):
        n_z = np.array([[0.0], [0.0], [1.0]])
        ef = np.array([[2.0 + 0j], [0j], [0j]])
        hf = np.array([[0j], [1.0 + 0j], [0j]])
        yield _field_case('hand-0.5W-' + dt_name, ef, hf, n_z, np.array([0.5]), dt), np.asarray(0.5, dtype=dt)

        hf_im = np.array([[0j], [1j], [0j]])
        yield _field_case('reactive-90deg-' + dt_name, ef, hf_im, n_z, np.array([0.5]), dt), np.asarray(0.0, dtype=dt)

        yield _field_case('normal-reversed-' + dt_name, ef, hf, -n_z, np.array([0.5]), dt), np.asarray(-0.5, dtype=dt)

        m = 17
        w = np.ascontiguousarray(np.linspace(0.5, 1.5, m), dtype=dt)
        w64 = w.astype(np.float64)
        ev = np.zeros((3, m), dtype=np.complex128)
        hv = np.zeros((3, m), dtype=np.complex128)
        ev[0, :] = 2.0 + 3j
        hv[1, :] = (2.0 + 3j) / 2.0  # |E0|^2 = 13, eta = 2 -> |E0|^2/eta = 6.5
        normals = np.zeros((3, m), dtype=np.float64)
        normals[2, :] = 1.0
        expected_pw = 0.5 * 6.5 * float(np.sum(w64, dtype=np.float64))
        yield _field_case('planewave-power-' + dt_name, ev, hv, normals, w, dt), np.asarray(expected_pw, dtype=dt)

        # Adjacent opposite-normal pairs cancel exactly (closed-surface flux balance).
        pair_n = np.array([[1.0, -1.0], [0.0, 0.0], [0.0, 0.0]])
        normals_c = np.tile(pair_n, (1, 4))
        ev_c = np.tile(np.array([[1.0 + 2.0j], [-0.5 + 1.0j], [0.3j]]), (1, 8))
        hv_c = np.tile(np.array([[0.2 - 0.1j], [0.8 + 0.4j], [-1.1 + 0.5j]]), (1, 8))
        w_c = np.array([0.7, 0.7, 1.1, 1.1, 0.4, 0.4, 2.0, 2.0], dtype=dt)
        yield _field_case('closed-surface-cancel-' + dt_name, ev_c, hv_c, normals_c, w_c, dt), np.asarray(0.0, dtype=dt)

        # Zero field yields zero power; common phase rotation leaves P invariant.
        base = cases.make((37,), dt_name, 555, PARAMS)
        zero_arr = {k: np.zeros_like(v) for k, v in base.arrays.items()}
        zero_arr['normal'] = base.arrays['normal'].copy()
        zero_arr['weight'] = base.arrays['weight'].copy()
        yield Case('zero-field-' + dt_name, zero_arr, {}), np.asarray(0.0, dtype=dt)

        alpha = 0.37
        c, s = np.cos(alpha), np.sin(alpha)
        rot_arr = {k: v.copy() for k, v in base.arrays.items()}
        for key in ('e', 'h'):
            re = base.arrays[key][0].copy()
            im = base.arrays[key][1].copy()
            rot_arr[key][0] = (c * re - s * im).astype(dt)
            rot_arr[key][1] = (s * re + c * im).astype(dt)
        yield Case('phase-invariance-' + dt_name, rot_arr, {}), cpu_reference(base.arrays, {})


def _bad_inputs(base):
    m = base['e'].shape[2]

    def clone(**changes):
        arrays = {k: np.array(v, copy=True) for k, v in base.items()}
        arrays.update(changes)
        return arrays

    return [
        clone(e=base['e'].astype(np.complex64)),
        clone(h=base['h'].astype(np.float64 if base['e'].dtype == np.float32 else np.float32)),
        clone(e=base['e'][0]),
        clone(e=base['e'][:, :2, :]),
        clone(e=np.zeros((2, 3, 0), dtype=base['e'].dtype)),
        clone(normal=base['normal'].reshape(m, 3)),
        clone(normal=base['normal'][:-1]),
        clone(weight=base['weight'].reshape(1, m)),
        clone(e=np.asfortranarray(base['e'])),
        clone(e=_unaligned_like(base['e'])),
        clone(h=base['h'][::-1]),
        clone(e=[1.0, 2.0]),
    ]


class SurfacePowerFluxTest(unittest.TestCase):
    def test_metadata(self):
        self.assertEqual(len(cases.CASES), 3)
        self.assertEqual(len(cases.SMALL), 3)
        self.assertEqual(cases.DTYPES, ('float32', 'float64'))
        json.dumps(cases.PARAMS)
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
            self.assertEqual(out.ndim, 0)
            self.assertTrue(out.flags.owndata)
            for k, v in case.arrays.items():
                np.testing.assert_array_equal(v, before[k])
                self.assertFalse(np.shares_memory(out, v))
            ref = cpu_reference(case.arrays, case.params)
            _assert_close(self, ref, expected)
        self.assertGreaterEqual(count, 6)

    def test_shapes_numpy(self):
        from emkernels import postprocess
        shapes = list(cases.SMALL) + list(cases.CASES)
        for i, shape in enumerate(shapes):
            for dt_name in cases.DTYPES:
                case = cases.make(shape, dt_name, 20270101 + i, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                for call in (get_operator(OP, 'numpy'), get_operator(OP, 'numpy', 'numpy_roll'), postprocess.surface_power_flux):
                    out = call(**case.arrays, **case.params)
                    self.assertEqual(out.shape, ())
                    self.assertIsInstance(out, np.ndarray)
                    _assert_close(self, out, expected)

    def test_explicit_numpy_roll(self):
        fn = get_operator(OP, 'numpy', 'numpy_roll')
        case = cases.make((257,), 'float64', 91, PARAMS)
        _assert_close(self, fn(**case.arrays), cpu_reference(case.arrays, {}))

    def test_contract_numpy(self):
        case = cases.make((32,), 'float32', 17, PARAMS)
        base = case.arrays
        fn = get_operator(OP, 'numpy')
        for bad in _bad_inputs(base):
            with self.assertRaises((TypeError, ValueError)):
                fn(**bad)
        with self.assertRaises((TypeError, ValueError)):
            fn(**base, backend='missing')
        with self.assertRaises((TypeError, ValueError)):
            fn(**base, implementation='cuda_b256')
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
    def test_cuda_precision_and_stream(self):
        import cupy as cp
        from emkernels import postprocess
        stream = cp.cuda.Stream(non_blocking=True)
        shapes = list(cases.SMALL) + list(cases.CASES)
        for i, shape in enumerate(shapes):
            for dt_name in cases.DTYPES:
                case = cases.make(shape, dt_name, 20270201 + i, cases.PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                before = {k: v.copy() for k, v in case.arrays.items()}
                with stream:
                    arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    outputs = [
                        get_operator(OP, 'cuda')(**arrays),
                        get_operator(OP, 'cuda', 'cuda_b256')(**arrays),
                        postprocess.surface_power_flux(**arrays, backend='cuda', implementation='cuda_b256'),
                    ]
                stream.synchronize()
                for out in outputs:
                    self.assertIsInstance(out, cp.ndarray)
                    self.assertEqual(out.shape, ())
                    self.assertEqual(out.dtype, cp.dtype(dt_name))
                    for value in arrays.values():
                        self.assertFalse(cp.may_share_memory(out, value))
                    _assert_close(self, cp.asnumpy(out), expected)
                for key, value in case.arrays.items():
                    np.testing.assert_array_equal(value, before[key])

        case = cases.make((17,), 'float64', 77, PARAMS)
        fn = get_operator(OP, 'cuda')
        with stream:
            base = {k: cp.asarray(v) for k, v in case.arrays.items()}
            out = fn(**base)
            self.assertTrue(np.isfinite(out.get()).all())
        stream.synchronize()
        base_c = {k: cp.asarray(v) for k, v in case.arrays.items()}
        dt_c = base_c['e'].dtype
        other_dt = cp.float64 if dt_c == cp.float32 else cp.float32
        cuda_bad_list = [
            dict(base_c, e=base_c['e'].astype(cp.complex64)),
            dict(base_c, h=base_c['h'].astype(other_dt)),
            dict(base_c, e=base_c['e'][0]),
            dict(base_c, e=base_c['e'][:, :2, :]),
            dict(base_c, normal=base_c['normal'][:-1]),
            dict(base_c, weight=base_c['weight'][:-1]),
            dict(base_c, e=base_c['e'][::-1]),
            dict(base_c, weight=base_c['weight'][::-1]),
            dict(base_c, e=np.asarray(case.arrays['e'])),
        ]
        for bad in cuda_bad_list:
            with self.assertRaises((TypeError, ValueError)):
                fn(**bad)
        with self.assertRaises((TypeError, ValueError)):
            get_operator(OP, 'cuda', 'numpy_roll')(**base_c)
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'missing')


if __name__ == '__main__':
    unittest.main()
