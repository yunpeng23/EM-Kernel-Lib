"""Independent CPU oracle, physical checks and NumPy/CUDA tests for geophysics.phase_tensor."""
import math
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from emkernels.test.geophysics.case_phase_tensor import CASES, DTYPES, PARAMS, SMALL, make

OP = 'geophysics.phase_tensor'
TOL32 = 3e-5
TOL64 = 2e-12


def cpu_reference(arrays, params):
    """Independent vectorized float64 Cramer-rule solve, cast to input dtype."""
    dtype = np.dtype(arrays['z'].dtype)
    z = np.asarray(arrays['z'], dtype=np.float64)
    x00, x01 = z[0, 0, 0], z[0, 0, 1]
    x10, x11 = z[0, 1, 0], z[0, 1, 1]
    y00, y01 = z[1, 0, 0], z[1, 0, 1]
    y10, y11 = z[1, 1, 0], z[1, 1, 1]
    det = x00 * x11 - x01 * x10
    out = np.empty((2, 2, z.shape[3]), dtype=np.float64)
    # Solve X [p00, p10]^T = [y00, y10]^T and X [p01, p11]^T = [y01, y11]^T.
    out[0, 0] = (y00 * x11 - x01 * y10) / det
    out[1, 0] = (x00 * y10 - y00 * x10) / det
    out[0, 1] = (y01 * x11 - x01 * y11) / det
    out[1, 1] = (x00 * y11 - y01 * x10) / det
    return np.ascontiguousarray(out.astype(dtype))



def _pack_z(x, y, dtype):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.shape[2]
    z = np.empty((2, 2, 2, n), dtype=dtype)
    z[0] = x
    z[1] = y
    return {'z': z}


def _phi_from_xy(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    single = (x.ndim == 2)
    if single:
        x = x[:, :, None]
        y = y[:, :, None]
    det = x[0, 0] * x[1, 1] - x[0, 1] * x[1, 0]
    out = np.empty((2, 2, x.shape[2]), dtype=np.float64)
    out[0, 0] = (x[1, 1] * y[0, 0] - x[0, 1] * y[1, 0]) / det
    out[0, 1] = (x[1, 1] * y[0, 1] - x[0, 1] * y[1, 1]) / det
    out[1, 0] = (x[0, 0] * y[1, 0] - x[1, 0] * y[0, 0]) / det
    out[1, 1] = (x[0, 0] * y[1, 1] - x[1, 0] * y[0, 1]) / det
    return out[:, :, 0] if single else out


def physical_checks():
    """Analytic 1D phase, scaling and rotation/skew cases as (Case, expected)."""
    for dtype in (np.dtype('float32'), np.dtype('float64')):
        tag = dtype.name
        # 1D hand case: Zxy = 1+i, Zyx = -1-i gives X = Y and Phi = I, beta = 0.
        x = np.array([[[0.0], [1.0]], [[-1.0], [0.0]]])
        y = np.array([[[0.0], [1.0]], [[-1.0], [0.0]]])
        expected = np.zeros((2, 2, 1), dtype=np.float64)
        expected[0, 0, 0] = 1.0
        expected[1, 1, 0] = 1.0
        yield Case('phase-hand-1d-' + tag, _pack_z(x, y, dtype), {}), expected.astype(dtype)

        # 1D analytic Z = [[0, Z0], [-Z0, 0]] with Z0 = r exp(i phi0): Phi = tan(phi0) I.
        phis = np.array([0.3, math.pi / 4.0, -0.4], dtype=np.float64)
        rs = np.array([2.5, 0.7, 1.8], dtype=np.float64)
        z0 = rs * (np.cos(phis) + 1j * np.sin(phis))
        n = len(phis)
        x = np.zeros((2, 2, n), dtype=np.float64)
        y = np.zeros((2, 2, n), dtype=np.float64)
        x[0, 1] = z0.real
        x[1, 0] = -z0.real
        y[0, 1] = z0.imag
        y[1, 0] = -z0.imag
        expected = np.zeros((2, 2, n), dtype=np.float64)
        expected[0, 0] = np.tan(phis)
        expected[1, 1] = np.tan(phis)
        yield Case('phase-1d-tan-' + tag, _pack_z(x, y, dtype), {}), expected.astype(dtype)

        # Non-symmetric 2D/3D-style response plus negative real scaling invariance.
        xb = np.array([[2.0, 0.5], [1.0, 3.0]])
        yb = np.array([[1.0, -2.0], [0.5, 4.0]])
        c = -3.5
        xx = np.stack((xb, c * xb), axis=-1)
        yy = np.stack((yb, c * yb), axis=-1)
        base_phi = _phi_from_xy(xb, yb)
        expected = np.stack((base_phi, base_phi), axis=-1)
        yield Case('phase-anisotropic-scale-' + tag, _pack_z(xx, yy, dtype), {}), expected.astype(dtype)

        # Horizontal rotation covariance: Z' = R Z R^T implies Phi' = R Phi R^T.
        base_x = np.array([[1.6, 0.4], [-0.2, 2.1]])
        base_y = np.array([[0.7, -0.5], [1.2, 0.9]])
        rots = []
        expected_list = []
        for theta in (0.0, 0.3, math.pi / 4.0):
            rot = np.array([[math.cos(theta), -math.sin(theta)],
                            [math.sin(theta), math.cos(theta)]])
            zr = rot @ (base_x + 1j * base_y) @ rot.T
            rots.append(zr)
            expected_list.append(rot @ _phi_from_xy(base_x, base_y) @ rot.T)
        z_all = np.stack(rots, axis=-1)
        n = z_all.shape[-1]
        z_in = np.empty((2, 2, 2, n), dtype=dtype)
        z_in[0] = z_all.real
        z_in[1] = z_all.imag
        expected = np.stack(expected_list, axis=-1)
        yield Case('phase-rotation-covariant-' + tag, {'z': z_in}, {}), expected.astype(dtype)



def _extreme_scale_checks():
    """Uniformly scaled analytic cases at float32/float64 overflow and underflow limits."""
    xb = np.array([[[2.0], [1.0]], [[1.0], [1.0]]])
    yb = np.array([[[1.0], [0.5]], [[-0.5], [2.0]]])
    expected_base = _phi_from_xy(xb, yb)
    specs = (
        (np.dtype('float32'), (2.0 ** 70, 2.0 ** -80, -(2.0 ** 70), -(2.0 ** -80))),
        (np.dtype('float64'), (2.0 ** 600, 2.0 ** -600, -(2.0 ** 600), -(2.0 ** -600))),
    )
    for dtype, scales in specs:
        for index, scale in enumerate(scales):
            name = 'phase-extreme-scale-%s-%d' % (dtype.name, index)
            yield (Case(name, _pack_z(xb * scale, yb * scale, dtype), {}),
                   expected_base.astype(dtype))


def _signed_zero_checks():
    """Signed-zero inputs whose exact results depend only on IEEE zero signs."""
    for dtype in DTYPES:
        dt = np.dtype(dtype)
        z = np.zeros((2, 2, 2, 3), dtype=dt)
        z[0, 0, 0] = 2.0
        z[0, 1, 1] = 2.0
        z[1, 0, 0, 0] = -0.0
        z[1, 0, 1, 0] = -0.0
        z[1, 1, 0, 0] = 0.0
        z[1, 1, 1, 0] = 0.0
        z[1, 0, 0, 1] = 0.0
        z[1, 0, 1, 1] = 0.0
        z[1, 1, 0, 1] = -0.0
        z[1, 1, 1, 1] = -0.0
        z[1, 0, 0, 2] = -0.0
        z[1, 0, 1, 2] = 3.0
        z[1, 1, 0, 2] = 0.0
        z[1, 1, 1, 2] = -0.0
        expected = np.zeros((2, 2, 3), dtype=dt)
        expected[0, 0, 0] = -0.0
        expected[0, 1, 0] = -0.0
        expected[1, 0, 0] = 0.0
        expected[1, 1, 0] = 0.0
        expected[0, 0, 1] = 0.0
        expected[0, 1, 1] = 0.0
        expected[1, 0, 1] = -0.0
        expected[1, 1, 1] = -0.0
        expected[0, 0, 2] = -0.0
        expected[0, 1, 2] = 1.5
        expected[1, 0, 2] = 0.0
        expected[1, 1, 2] = -0.0
        yield Case('phase-signed-zero-' + dt.name, {'z': z}, {}), expected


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
        for dtype in DTYPES:
            tol = _tol(dtype)
            case = make((23,), dtype, 5151, dict(PARAMS))
            f = get_operator(OP, 'numpy')
            phi = f(**case.arrays)
            # Real scaling of Z leaves X^{-1} Y unchanged (both signs of c).
            for scale in (3.25, -0.75):
                scaled_input = (case.arrays['z'] * np.dtype(dtype).type(scale)).astype(dtype)
                scaled = f(z=scaled_input)
                np.testing.assert_allclose(scaled, phi, rtol=tol, atol=tol)
            # Skew angle beta derived from non-symmetric Phi is well-defined and not universally zero.
            skews = []
            for pc, _ in physical_checks():
                if pc.name.startswith('phase-anisotropic-scale-'):
                    out = f(**pc.arrays)
                    beta = 0.5 * np.arctan2(out[0, 1] - out[1, 0], out[0, 0] + out[1, 1])
                    skews.append(np.max(np.abs(beta)))
            self.assertTrue(skews and max(skews) > 0.05)
            self.assertTrue(np.all(np.isfinite(phi)))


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
                v.astype(np.float16),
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
        _assert_close(self, f(**other, **case.params), cpu_reference(other, case.params))
        with self.assertRaises(ValueError):
            f(**arrays, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, implementation='missing-implementation')
        with self.assertRaises(ValueError):
            f(**arrays, implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing-implementation')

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
            bad['z'] = device['z'][..., ::-1]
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


    def test_extreme_scale_numpy(self):
        f_default = get_operator(OP, 'numpy')
        f_explicit = get_operator(OP, 'numpy', 'numpy_roll')
        count = 0
        for case, expected in _extreme_scale_checks():
            count += 1
            self.assertIsInstance(case, Case)
            with self.subTest(name=case.name):
                for f in (f_default, f_explicit):
                    _assert_close(self, f(**case.arrays, **case.params), expected)
        self.assertGreaterEqual(count, 8)

    def test_signed_zero_branches_numpy(self):
        for implementation in ('default', 'numpy_roll'):
            f = get_operator(OP, 'numpy', implementation)
            for case, expected in _signed_zero_checks():
                with self.subTest(name=case.name, implementation=implementation):
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, expected)
                    np.testing.assert_array_equal(np.signbit(out), np.signbit(expected))

    def test_invalid_inputs_contract_numpy(self):
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            case = make((7,), dtype, 9301, dict(PARAMS))
            z = case.arrays['z']
            snapshot = z.copy()
            bad_values = [
                z.astype(np.bool_),
                z.astype(np.float16),
                z.astype(np.complex64),
                z.astype(np.int32),
                z.astype(np.int64),
                z[..., :0],
                z[:1],
                np.zeros((2, 2, 1, z.shape[3]), dtype=z.dtype),
                np.zeros((2, 1, 2, z.shape[3]), dtype=z.dtype),
                np.zeros((2, 2, z.shape[3]), dtype=z.dtype),
                z[None, ...],
                z.reshape(-1),
                z[..., ::-1],
                _unaligned_like(z),
                0.0,
                [1.0, 2.0],
                None,
            ]
            for bad in bad_values:
                with self.subTest(dtype=dtype, bad=type(bad).__name__):
                    with self.assertRaises((TypeError, ValueError)):
                        f(z=bad)
            with self.assertRaises(ValueError):
                f(z=z, backend='not-a-backend')
            with self.assertRaises((TypeError, ValueError)):
                f(z=z, backend=17)
            with self.assertRaises(ValueError):
                f(z=z, implementation='missing-implementation')
            with self.assertRaises(ValueError):
                f(z=z, implementation='cuda_b256')
            np.testing.assert_array_equal(z, snapshot)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_extreme_scale_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda', 'cuda_b256')
        for case, expected in _extreme_scale_checks():
            device = {'z': cp.asarray(case.arrays['z'])}
            out = f(**device, **case.params)
            cp.cuda.get_current_stream().synchronize()
            with self.subTest(name=case.name):
                _assert_close(self, out.get(), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_signed_zero_branches_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda', 'cuda_b256')
        for case, expected in _signed_zero_checks():
            device = {'z': cp.asarray(case.arrays['z'])}
            out = f(**device, **case.params)
            cp.cuda.get_current_stream().synchronize()
            with self.subTest(name=case.name):
                got = out.get()
                _assert_close(self, got, expected)
                np.testing.assert_array_equal(np.signbit(got), np.signbit(expected))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_invalid_inputs_contract_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        for dtype in DTYPES:
            case = make((9,), dtype, 9401, dict(PARAMS))
            host = case.arrays['z']
            snapshot = host.copy()
            z = cp.asarray(host)
            bad_values = [
                host,
                z.astype(cp.bool_),
                z.astype(cp.float16),
                z.astype(cp.complex64),
                z.astype(cp.int32),
                z.astype(cp.int64),
                z[..., :0],
                z[:1],
                z[:, :, :1, :],
                z.reshape(-1),
                z[None, ...],
                z[..., ::-1],
                0.0,
                [1.0, 2.0],
                None,
            ]
            for bad in bad_values:
                with self.subTest(dtype=dtype, bad=type(bad).__name__):
                    with self.assertRaises((TypeError, ValueError)):
                        f(z=bad)
            with self.assertRaises(ValueError):
                f(z=z, backend='not-a-backend')
            with self.assertRaises((TypeError, ValueError)):
                f(z=z, backend='numpy')
            with self.assertRaises(ValueError):
                f(z=z, implementation='missing-implementation')
            with self.assertRaises(ValueError):
                f(z=z, implementation='numpy_roll')
            with self.assertRaises(ValueError):
                get_operator(OP, 'cuda', 'missing-implementation')
            with self.assertRaises(ValueError):
                get_operator(OP, 'numpy', 'cuda_b256')
            if cp.cuda.runtime.getDeviceCount() > 1:
                current = cp.cuda.Device().id
                other = (current + 1) % cp.cuda.runtime.getDeviceCount()
                with cp.cuda.Device(other):
                    z_other = cp.asarray(host)
                with cp.cuda.Device(current):
                    with self.assertRaises(ValueError):
                        f(z=z_other)
            np.testing.assert_array_equal(cp.asnumpy(z), snapshot)


if __name__ == '__main__':
    unittest.main()
