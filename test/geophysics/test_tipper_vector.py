"""Independent CPU oracle, physical checks and NumPy/CUDA tests for geophysics.tipper_vector."""
import math
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from emkernels.test.geophysics.case_tipper_vector import CASES, DTYPES, PARAMS, SMALL, make

OP = 'geophysics.tipper_vector'
TOL32 = 3e-5
TOL64 = 2e-12


def cpu_reference(arrays, params):
    """Independent vectorized complex128 linear solve, cast to plane dtype."""
    dtype = np.dtype(arrays['h_horizontal'].dtype)
    hh = np.asarray(arrays['h_horizontal'], dtype=np.float64)
    hv = np.asarray(arrays['h_vertical'], dtype=np.float64)
    hx0 = hh[0, 0, 0] + 1j * hh[1, 0, 0]
    hy0 = hh[0, 0, 1] + 1j * hh[1, 0, 1]
    hx1 = hh[0, 1, 0] + 1j * hh[1, 1, 0]
    hy1 = hh[0, 1, 1] + 1j * hh[1, 1, 1]
    hz0 = hv[0, 0] + 1j * hv[1, 0]
    hz1 = hv[0, 1] + 1j * hv[1, 1]
    det = hx0 * hy1 - hy0 * hx1
    tzx = (hz0 * hy1 - hy0 * hz1) / det
    tzy = (hx0 * hz1 - hz0 * hx1) / det
    result = np.empty((2, 2, hh.shape[3]), dtype=dtype)
    result[0, 0] = tzx.real
    result[0, 1] = tzy.real
    result[1, 0] = tzx.imag
    result[1, 1] = tzy.imag
    return np.ascontiguousarray(result)



def _pack_h(hx0, hy0, hx1, hy1, hz0, hz1, dtype):
    arrays_c = [np.asarray(a, dtype=np.complex128) for a in (hx0, hy0, hx1, hy1)]
    hz = [np.asarray(hz0, dtype=np.complex128), np.asarray(hz1, dtype=np.complex128)]
    n = arrays_c[0].shape[-1]
    hh = np.empty((2, 2, 2, n), dtype=dtype)
    hv = np.empty((2, 2, n), dtype=dtype)
    for pol in (0, 1):
        hx = arrays_c[0] if pol == 0 else arrays_c[2]
        hy = arrays_c[1] if pol == 0 else arrays_c[3]
        hh[0, pol, 0] = hx.real
        hh[1, pol, 0] = hx.imag
        hh[0, pol, 1] = hy.real
        hh[1, pol, 1] = hy.imag
        hv[0, pol] = hz[pol].real
        hv[1, pol] = hz[pol].imag
    return {'h_horizontal': hh, 'h_vertical': hv}


def _expected_t(tzx, tzy, dtype):
    tzx = np.asarray(tzx, dtype=np.complex128)
    tzy = np.asarray(tzy, dtype=np.complex128)
    n = tzx.shape[-1]
    out = np.empty((2, 2, n), dtype=dtype)
    out[0, 0] = tzx.real
    out[0, 1] = tzy.real
    out[1, 0] = tzx.imag
    out[1, 1] = tzy.imag
    return out


def physical_checks():
    """Hand recovery, known-T synthesis, mixing and rotation cases."""
    for dtype in (np.dtype('float32'), np.dtype('float64')):
        tag = dtype.name
        # Hand case: identity horizontal matrix, Hz directly equals T.
        tzx = np.array([0.25 - 0.5j])
        tzy = np.array([0.0 + 1.5j])
        arrays = _pack_h(np.array([1.0 + 0j]), np.array([0.0 + 0j]),
                         np.array([0.0 + 0j]), np.array([1.0 + 0j]),
                         tzx, tzy, dtype)
        yield Case('tipper-hand-identity-' + tag, arrays, {}), _expected_t(tzx, tzy, dtype)

        # Known-T forward synthesis at 3 sites (with complex per-site field scale).
        hx0 = np.array([1.2 + 0.3j]) * np.array([1.0, 1.6 - 0.4j, 0.7 + 0.5j])
        hy0 = np.array([0.15 - 0.1j]) * np.array([1.0, 1.6 - 0.4j, 0.7 + 0.5j])
        hx1 = np.array([-0.2 + 0.25j]) * np.array([1.0, 1.6 - 0.4j, 0.7 + 0.5j])
        hy1 = np.array([1.1 - 0.2j]) * np.array([1.0, 1.6 - 0.4j, 0.7 + 0.5j])
        tzx = np.array([0.2 - 0.1j, -0.3 + 0.15j, 0.05 + 0.4j])
        tzy = np.array([-0.1 + 0.3j, 0.25 + 0.1j, -0.2 - 0.2j])
        hz0 = tzx * hx0 + tzy * hy0
        hz1 = tzx * hx1 + tzy * hy1
        arrays = _pack_h(hx0, hy0, hx1, hy1, hz0, hz1, dtype)
        yield Case('tipper-known-t-synthesis-' + tag, arrays, {}), _expected_t(tzx, tzy, dtype)

        # Polarization mixing: linear combinations of equations preserve T.
        c00, c01 = 1.3 + 0.2j, 0.4 - 0.5j
        c10, c11 = -0.7 + 0.6j, 0.9 + 0.3j
        bx0 = np.array([1.3 - 0.2j])
        by0 = np.array([-0.4 + 0.3j])
        bx1 = np.array([0.5 + 0.8j])
        by1 = np.array([1.7 - 0.6j])
        btzx = np.array([-0.18 + 0.27j])
        btzy = np.array([0.31 - 0.12j])
        bz0 = btzx * bx0 + btzy * by0
        bz1 = btzx * bx1 + btzy * by1
        mx0 = c00 * bx0 + c01 * bx1
        my0 = c00 * by0 + c01 * by1
        mz0 = c00 * bz0 + c01 * bz1
        mx1 = c10 * bx0 + c11 * bx1
        my1 = c10 * by0 + c11 * by1
        mz1 = c10 * bz0 + c11 * bz1
        arrays = _pack_h(mx0, my0, mx1, my1, mz0, mz1, dtype)
        yield Case('tipper-polarization-mixing-' + tag, arrays, {}), _expected_t(btzx, btzy, dtype)

        # Linearity in Hz: same Hh at two sites with Hz and alpha*Hz gives T and alpha*T.
        alpha = 2.0 - 1.0j
        lin_arrays = _pack_h(
            np.concatenate((bx0, bx0)), np.concatenate((by0, by0)),
            np.concatenate((bx1, bx1)), np.concatenate((by1, by1)),
            np.concatenate((bz0, alpha * bz0)), np.concatenate((bz1, alpha * bz1)),
            dtype)
        lin_expected = _expected_t(
            np.concatenate((btzx, alpha * btzx)),
            np.concatenate((btzy, alpha * btzy)), dtype)
        yield Case('tipper-linearity-alpha-' + tag, lin_arrays, {}), lin_expected

        # Horizontal rotation covariance: Hz unchanged, horizontal H and T rotate by R.
        theta = 0.3
        cs, sn = math.cos(theta), math.sin(theta)
        rx0 = cs * bx0 - sn * by0
        ry0 = sn * bx0 + cs * by0
        rx1 = cs * bx1 - sn * by1
        ry1 = sn * bx1 + cs * by1
        rtzx = cs * btzx - sn * btzy
        rtzy = sn * btzx + cs * btzy
        rot_arrays = _pack_h(rx0, ry0, rx1, ry1, bz0, bz1, dtype)
        rot_expected = _expected_t(rtzx, rtzy, dtype)
        yield Case('tipper-rotation-covariant-' + tag, rot_arrays, {}), rot_expected



def _tol(dtype):
    return TOL32 if np.dtype(dtype) == np.dtype('float32') else TOL64


def _assert_close(test, actual, expected):
    dtype = np.dtype(expected.dtype)
    tol = _tol(dtype)
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, dtype)
    test.assertTrue(np.all(np.isfinite(actual)), 'non-finite output')
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _unaligned_like(v):
    raw = np.empty(v.nbytes + 1, dtype=np.uint8)
    arr = raw[1:].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr


def _unaligned_like_cuda(v, cp):
    raw = cp.empty(v.nbytes + 1, dtype=cp.uint8)
    arr = cp.ndarray(v.shape, dtype=v.dtype, memptr=raw.data + 1)
    arr[...] = v
    return arr


def _scaled_analytic_cases():
    """Uniformly scaled analytic cases with exact representable outputs."""
    tzx = np.array([0.25 - 0.5j])
    tzy = np.array([0.5 + 0.75j])
    for dtype_name in DTYPES:
        dtype = np.dtype(dtype_name)
        exponents = (125, -125) if dtype_name == 'float32' else (1000, -1000)
        for exponent in exponents:
            scale = 2.0 ** exponent
            hx0 = np.array([scale + 0j])
            hy0 = np.zeros(1, dtype=np.complex128)
            hx1 = np.zeros(1, dtype=np.complex128)
            hy1 = np.array([scale + 0j])
            hz0 = tzx * scale
            hz1 = tzy * scale
            arrays = _pack_h(hx0, hy0, hx1, hy1, hz0, hz1, dtype)
            case = Case(f'tipper-scaled-{dtype_name}-{exponent}', arrays, {})
            yield case, _expected_t(tzx, tzy, dtype)


def _signed_zero_cases():
    """Signed-zero inputs and complex-division branch selections."""
    sites = (
        (1.0 + 0.0j, complex(-0.0, 0.0), complex(0.0, -0.0), 1.0 + 0.0j,
         0.25 - 0.5j, complex(-0.0, 0.75)),
        (-1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, 2.0 + 0.0j,
         0.5 - 0.25j, 0.25 + 0.5j),
        (1.0 + 0.0j, 0.0 + 1.0j, 1.0 + 0.0j, 0.0 - 1.0j,
         0.25 - 0.5j, 0.5 + 0.75j),
        (1.0 + 0.0j, 0.0 - 1.0j, 1.0 + 0.0j, 0.0 + 1.0j,
         0.5 + 0.0j, complex(-0.25, -0.0)),
        (1.0 + 0.0j, complex(-0.0, 0.0), complex(0.0, -0.0), 1.0 + 0.0j,
         complex(0.0, -0.0), complex(-0.0, 0.0)),
    )
    for dtype_name in DTYPES:
        dtype = np.dtype(dtype_name)
        hx0 = np.array([s[0] for s in sites])
        hy0 = np.array([s[1] for s in sites])
        hx1 = np.array([s[2] for s in sites])
        hy1 = np.array([s[3] for s in sites])
        tzx = np.array([s[4] for s in sites])
        tzy = np.array([s[5] for s in sites])
        hz0 = tzx * hx0 + tzy * hy0
        hz1 = tzx * hx1 + tzy * hy1
        arrays = _pack_h(hx0, hy0, hx1, hy1, hz0, hz1, dtype)
        case = Case('tipper-signed-zero-' + dtype_name, arrays, {})
        yield case, _expected_t(tzx, tzy, dtype)


class OperatorTest(unittest.TestCase):
    def test_numpy(self):
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL):
                with self.subTest(dtype=dtype, shape=shape):
                    case = make(shape, dtype, 7100 + index, dict(PARAMS))
                    ref = cpu_reference(case.arrays, case.params)
                    self.assertEqual(ref.shape, (2, 2, shape[0]))
                    self.assertEqual(ref.dtype, np.dtype(dtype))
                    snapshots = {k: v.copy() for k, v in case.arrays.items()}
                    for implementation in ('default', 'numpy_roll'):
                        f = get_operator(OP, 'numpy', implementation)
                        out = f(**case.arrays, **case.params)
                        _assert_close(self, out, ref)
                        self.assertTrue(out.flags.c_contiguous)
                        for key, value in case.arrays.items():
                            self.assertFalse(np.shares_memory(out, value))
                            np.testing.assert_array_equal(value, snapshots[key])

    def test_workload_cases_numpy(self):
        self.assertEqual(len(CASES), 3)
        self.assertEqual(len(SMALL), 3)
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            for index, shape in enumerate(CASES):
                with self.subTest(dtype=dtype, shape=shape):
                    case = make(shape, dtype, 20270101 + index, dict(PARAMS))
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, cpu_reference(case.arrays, case.params))

    def test_physical_checks_numpy(self):
        f_default = get_operator(OP, 'numpy')
        f_explicit = get_operator(OP, 'numpy', 'numpy_roll')
        count = 0
        for case, expected in physical_checks():
            count += 1
            self.assertIsInstance(case, Case)
            with self.subTest(name=case.name):
                for f in (f_default, f_explicit):
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, expected)
                _assert_close(self, cpu_reference(case.arrays, case.params), expected)
        self.assertGreaterEqual(count, 4)

    def test_listed_implementations(self):
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))

    def test_station_independence(self):
        f = get_operator(OP, 'numpy')
        case = make((19,), 'float64', 4242, dict(PARAMS))
        baseline = f(**case.arrays, **case.params)
        for key in case.arrays:
            modified = {k: v.copy() for k, v in case.arrays.items()}
            value = modified[key]
            flat = value.reshape((-1, 19))
            flat[:, 7] += 0.37
            out = f(**modified, **case.params)
            mask = np.ones(19, dtype=bool)
            mask[7] = False
            with self.subTest(key=key):
                self.assertTrue(np.array_equal(out[..., mask], baseline[..., mask]))
                _assert_close(self, out, cpu_reference(modified, case.params))

    def test_identities(self):
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            tol = _tol(dtype)
            case = make((31,), dtype, 6161, dict(PARAMS))
            out = f(**case.arrays, **case.params)
            hh = case.arrays['h_horizontal'].astype(np.float64)
            hv = case.arrays['h_vertical'].astype(np.float64)
            tzx = out[0, 0].astype(np.float64) + 1j * out[1, 0].astype(np.float64)
            tzy = out[0, 1].astype(np.float64) + 1j * out[1, 1].astype(np.float64)
            for pol in (0, 1):
                hx = hh[0, pol, 0] + 1j * hh[1, pol, 0]
                hy = hh[0, pol, 1] + 1j * hh[1, pol, 1]
                hz = hv[0, pol] + 1j * hv[1, pol]
                residual = hz - (tzx * hx + tzy * hy)
                np.testing.assert_allclose(residual, 0.0, rtol=tol, atol=tol)
            # Homogeneous vertical field gives exactly zero tipper.
            zero_hv = np.zeros_like(case.arrays['h_vertical'])
            zeros = f(h_horizontal=case.arrays['h_horizontal'], h_vertical=zero_hv)
            self.assertTrue(np.all(zeros == 0))


    def test_contract(self):
        f = get_operator(OP, 'numpy')
        case = make((7,), 'float32', 9001, dict(PARAMS))
        arrays = case.arrays
        keys = tuple(arrays.keys())
        for key in keys:
            v = arrays[key]
            bad_values = [
                v[..., :0],
                v[:1],
                v[..., ::-1],
                v[None, ...],
                v.reshape(-1),
                _unaligned_like(v),
                v.astype(np.float64),
                v.astype(np.complex64),
                v.astype(np.int32),
                1.0,
                [1.0, 2.0],
                None,
            ]
            if key != keys[0]:
                bad_values.append(v[..., :6])
            for bad in bad_values:
                modified = dict(arrays)
                modified[key] = bad
                with self.subTest(key=key, shape=np.shape(bad)):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**modified, **case.params)
        other = dict(arrays)
        other[keys[-1]] = other[keys[-1]].astype(np.float64)
        with self.assertRaises((TypeError, ValueError)):
            f(**other, **case.params)
        with self.assertRaises(ValueError):
            f(**arrays, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, implementation='missing-implementation')
        with self.assertRaises(ValueError):
            f(**arrays, implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing-implementation')

    def test_contract_numpy_extra(self):
        f = get_operator(OP, 'numpy')
        case = make((7,), 'float32', 9003, dict(PARAMS))
        arrays = case.arrays
        snapshots = {k: v.copy() for k, v in arrays.items()}
        for key in ('h_horizontal', 'h_vertical'):
            v = arrays[key]
            bad_values = (
                v[..., :0],
                v[..., :6],
                v[..., ::-1],
                _unaligned_like(v),
                v.astype(np.float64),
                v.astype(np.complex64),
            )
            for bad in bad_values:
                modified = dict(arrays)
                modified[key] = bad
                with self.subTest(key=key, shape=np.shape(bad), kind=type(bad).__name__):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**modified, **case.params)
        with self.assertRaises(ValueError):
            f(**arrays, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, implementation='cuda_b256')
        for key, value in arrays.items():
            np.testing.assert_array_equal(value, snapshots[key])

    def test_scaled_analytic_numpy(self):
        f_default = get_operator(OP, 'numpy')
        f_explicit = get_operator(OP, 'numpy', 'numpy_roll')
        for case, expected in _scaled_analytic_cases():
            for f in (f_default, f_explicit):
                out = f(**case.arrays, **case.params)
                with self.subTest(name=case.name):
                    _assert_close(self, out, expected)

    def test_signed_zero_branches_numpy(self):
        f_default = get_operator(OP, 'numpy')
        f_explicit = get_operator(OP, 'numpy', 'numpy_roll')
        for case, expected in _signed_zero_cases():
            for f in (f_default, f_explicit):
                out = f(**case.arrays, **case.params)
                with self.subTest(name=case.name):
                    _assert_close(self, out, expected)
                    self.assertTrue(np.all(out[..., -1] == 0))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_contract_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        case = make((7,), 'float32', 9002, dict(PARAMS))
        device = {k: cp.asarray(v) for k, v in case.arrays.items()}
        snapshots = {k: v.copy() for k, v in device.items()}
        keys = ('h_horizontal', 'h_vertical')
        for key in keys:
            v = device[key]
            bad_values = [
                v[..., :0],
                v[:1],
                v[..., ::-1],
                v[None, ...],
                v.reshape(-1),
                _unaligned_like_cuda(v, cp),
                v.astype(cp.float64),
                v.astype(cp.complex64),
                v.astype(cp.int32),
                1.0,
                [1.0, 2.0],
                None,
            ]
            if key != keys[0]:
                bad_values.append(v[..., :6])
            for bad in bad_values:
                modified = dict(device)
                modified[key] = bad
                with self.subTest(key=key, shape=np.shape(bad), kind=type(bad).__name__):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**modified, **case.params)
        other = dict(device)
        other[keys[-1]] = other[keys[-1]].astype(cp.float64)
        with self.assertRaises((TypeError, ValueError)):
            f(**other, **case.params)
        with self.assertRaises(ValueError):
            f(**device, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**device, implementation='numpy_roll')
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'numpy_roll')
        if cp.cuda.runtime.getDeviceCount() > 1:
            current = cp.cuda.Device().id
            other_id = 1 if current == 0 else 0
            with cp.cuda.Device(other_id):
                wrong = cp.asarray(case.arrays['h_horizontal'])
            moved = dict(device)
            moved['h_horizontal'] = wrong
            with self.assertRaises(ValueError):
                f(**moved, **case.params)
        for key, value in device.items():
            np.testing.assert_array_equal(value.get(), snapshots[key].get())

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_scaled_analytic_cuda(self):
        import cupy as cp
        f_default = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        stream = cp.cuda.Stream(non_blocking=True)
        for case, expected in _scaled_analytic_cases():
            with stream:
                device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                outs = [f(**device, **case.params) for f in (f_default, f_explicit)]
            stream.synchronize()
            for out in outs:
                with self.subTest(name=case.name):
                    _assert_close(self, out.get(), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_signed_zero_branches_cuda(self):
        import cupy as cp
        f_default = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        stream = cp.cuda.Stream(non_blocking=True)
        for case, expected in _signed_zero_cases():
            with stream:
                device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                outs = [f(**device, **case.params) for f in (f_default, f_explicit)]
            stream.synchronize()
            for out in outs:
                with self.subTest(name=case.name):
                    actual = out.get()
                    _assert_close(self, actual, expected)
                    self.assertTrue(np.all(actual[..., -1] == 0))

    def test_case_module(self):
        import json
        json.dumps(PARAMS)
        case = make(SMALL[0], DTYPES[0], 11, None)
        self.assertIsInstance(case, Case)
        self.assertIsInstance(case.params, dict)
        for bad_shape in ((), (0,), (2, 3), (-1,)):
            with self.assertRaises((TypeError, ValueError)):
                make(bad_shape, 'float32', 1)
        with self.assertRaises((TypeError, ValueError)):
            make(SMALL[0], 'float16', 1)
        with self.assertRaises((TypeError, ValueError)):
            make(SMALL[0], 'complex64', 1)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
        import cupy as cp
        stream = cp.cuda.Stream(non_blocking=True)
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL):
                case = make(shape, dtype, 8200 + index, dict(PARAMS))
                expected = cpu_reference(case.arrays, case.params)
                with stream:
                    device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    snapshots = {k: v.copy() for k, v in device.items()}
                    outs = []
                    for implementation in ('default', 'cuda_b256'):
                        f = get_operator(OP, 'cuda', implementation)
                        outs.append(f(**device, **case.params))
                stream.synchronize()
                for out in outs:
                    with self.subTest(dtype=dtype, shape=shape):
                        _assert_close(self, out.get(), expected)
                        for key, value in device.items():
                            np.testing.assert_array_equal(value.get(), snapshots[key].get())
                            self.assertFalse(cp.may_share_memory(out, value))
        for case, expected in physical_checks():
            with stream:
                device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = get_operator(OP, 'cuda', 'cuda_b256')(**device, **case.params)
            stream.synchronize()
            with self.subTest(physical=case.name):
                _assert_close(self, out.get(), expected)
        case = make((7,), 'float32', 8300, dict(PARAMS))
        with stream:
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            bad = dict(device)
            bad['h_horizontal'] = device['h_horizontal'][..., ::-1]
            with self.assertRaises((TypeError, ValueError)):
                get_operator(OP, 'cuda')(**bad, **case.params)
            with self.assertRaises(ValueError):
                get_operator(OP, 'cuda', 'numpy_roll')(**device, **case.params)
        stream.synchronize()

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_workload_cases_both_precisions(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        for dtype in DTYPES:
            for index, shape in enumerate(CASES):
                case = make(shape, dtype, 20270111 + index, dict(PARAMS))
                device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = f(**device, **case.params)
                cp.cuda.get_current_stream().synchronize()
                with self.subTest(dtype=dtype, shape=shape):
                    _assert_close(self, out.get(), cpu_reference(case.arrays, case.params))


if __name__ == '__main__':
    unittest.main()
