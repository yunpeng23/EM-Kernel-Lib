"""Independent vectorized oracle, physical checks and contract tests for geophysics.apparent_resistivity."""
import json
import math
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels.registry import get_operator, list_implementations, list_operators

try:
    from emkernels.test.geophysics import case_apparent_resistivity as cases
except ImportError:
    import case_apparent_resistivity as cases

OP = 'geophysics.apparent_resistivity'
TOL = {np.dtype('float32'): 3e-5, np.dtype('float64'): 2e-12}
SEEDS = (20270101, 20270102, 20270103)

def _tol(dtype):
    return TOL[np.dtype(dtype)]


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    tol = _tol(expected.dtype)
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


def _unaligned_like(v):
    raw = np.empty(v.nbytes + 1, dtype=np.uint8)
    arr = raw[1:].view(v.dtype).reshape(v.shape)
    arr[...] = v
    return arr


def _common_bad_array_variants(value):
    # This operator accepts a single field array, so the other supported
    # real precision is valid input (checked separately), not a mixed-dtype error.
    return (
        value.astype(np.int32),
        value.astype(np.float16),
        value.astype(np.complex64),
        value[..., ::-1],
        value[..., :0],
        value[None, ...],
        value.reshape(-1),
        value[:1],
        _unaligned_like(value),
        None,
        1.0,
    )


def cpu_reference(arrays, params):
    """Independent vectorized float64 formula reference cast to input dtype."""
    z = arrays['z']
    dtype = z.dtype
    zd = np.asarray(z, dtype=np.float64)
    n = z.shape[-1]
    scale = float(params['omega']) * float(params['mu'])
    out = np.empty((2, 2, n), dtype=np.float64)
    for mode, (row, col) in enumerate(((0, 1), (1, 0))):
        xr = zd[0, row, col]
        xi = zd[1, row, col]
        out[0, mode] = (xr * xr + xi * xi) / scale
        phi = np.arctan2(xi, xr)
        phi[(xr == 0.0) & (xi == 0.0)] = 0.0
        out[1, mode] = phi
    return out.astype(dtype)


def _z_from_modes(xy, yx, dtype, xx=0.0, yy=0.0):
    # xy, yx: complex or scalar arrays of length N.
    xy = np.asarray(xy, dtype=np.complex128)
    yx = np.asarray(yx, dtype=np.complex128)
    n = xy.shape[0]
    z = np.zeros((2, 2, 2, n), dtype=dtype)
    z[0, 0, 1] = xy.real
    z[1, 0, 1] = xy.imag
    z[0, 1, 0] = yx.real
    z[1, 1, 0] = yx.imag
    z[0, 0, 0] = xx
    z[1, 0, 0] = xx
    z[0, 1, 1] = yy
    z[1, 1, 1] = yy
    return np.ascontiguousarray(z, dtype=dtype)


def physical_checks():
    """Analytic, hand-computed and branch/zero cases as (Case, expected) pairs."""
    for dt in (np.float32, np.float64):
        tag = np.dtype(dt).name
        params = {'omega': 2.0, 'mu': 0.5}
        # Section 2.2 hand example with arbitrary diagonal values (must be ignored).
        z = _z_from_modes(np.array([2.0 + 3.0j]), np.array([-2.0 - 3.0j]), dt,
                          xx=123.0, yy=-55.0)
        expected = np.empty((2, 2, 1), dtype=dt)
        expected[0, 0, 0] = 13.0
        expected[0, 1, 0] = 13.0
        expected[1, 0, 0] = math.atan2(3.0, 2.0)
        expected[1, 1, 0] = math.atan2(-3.0, -2.0)
        yield Case('apparent-hand-' + tag, {'z': z}, dict(params)), expected

        # 1D isotropic half-space: Z_xy = sqrt(omega mu rho) e^{i pi/4}, Z_yx = -Z_xy.
        omega, mu = 3.7, 0.8
        rhos = np.array([1.0, 37.5, 400.0])
        z0 = np.sqrt(omega * mu * rhos) * np.exp(1j * math.pi / 4.0)
        z = _z_from_modes(z0, -z0, dt, xx=99.0, yy=-99.0)
        expected = np.empty((2, 2, 3), dtype=np.float64)
        expected[0, 0] = rhos
        expected[0, 1] = rhos
        expected[1, 0] = math.pi / 4.0
        expected[1, 1] = -3.0 * math.pi / 4.0
        yield (Case('apparent-halfspace-' + tag, {'z': z},
                    {'omega': omega, 'mu': mu}),
               expected.astype(dt))

        # Quadrant branches and exact signed-zero pair (zero branch must give phi=0).
        xy = np.array([2.0 + 0j, 0.0 + 2j, 0.0 - 2j, -2.0 + 0j, 0.0 + 0j,
                       complex(-0.0, -0.0), -3.0 + 1e-3j, -3.0 - 1e-3j])
        yx = np.array([-2.0 - 1j, 1.5 + 0j, 0.0 - 1.5j, 0.0 + 0j, 2.0 + 2j,
                       0.0 + 0j, 0.0 + 1j, -1.0 - 1j])
        z = _z_from_modes(xy, yx, dt)
        # Compute expected from the exact (rounded) array values so branch cuts match.
        zf = z.astype(np.float64)
        expected = np.empty((2, 2, xy.shape[0]), dtype=np.float64)
        for mode, (row, col) in enumerate(((0, 1), (1, 0))):
            xr, xi = zf[0, row, col], zf[1, row, col]
            expected[0, mode] = (xr * xr + xi * xi) / (params['omega'] * params['mu'])
            for i in range(xr.shape[0]):
                expected[1, mode, i] = (0.0 if (xr[i] == 0.0 and xi[i] == 0.0)
                                        else math.atan2(xi[i], xr[i]))
        yield Case('apparent-branches-zero-' + tag, {'z': z}, dict(params)), expected.astype(dt)


def _scaled_analytic_checks():
    """Adversarial uniformly scaled analytic cases with representable outputs."""
    for dt, big, tiny, ratio_big, ratio_tiny in (
            (np.float32, 1e20, 1e25, 1e-10, 1e15),
            (np.float64, 1e200, 1e200, 1e-100, 1e150)):
        tag = np.dtype(dt).name
        for label, s in (('large', big), ('small', 1.0 / tiny)):
            z = _z_from_modes(np.array([(2.0 + 3.0j) * s]),
                              np.array([(-2.0 - 3.0j) * s]), dt,
                              xx=17.0 * s, yy=-19.0 * s)
            expected = np.empty((2, 2, 1), dtype=dt)
            expected[0, :, 0] = 13.0
            expected[1, 0, 0] = math.atan2(3.0, 2.0)
            expected[1, 1, 0] = math.atan2(-3.0, -2.0)
            yield (Case('apparent-scaled-hand-' + label + '-' + tag,
                        {'z': z}, {'omega': s, 'mu': s}), expected)
            z0 = s * complex(math.cos(math.pi / 4.0), math.sin(math.pi / 4.0))
            z = _z_from_modes(np.array([z0]), np.array([-z0]), dt)
            expected = np.empty((2, 2, 1), dtype=dt)
            expected[0, :, 0] = 1.0
            expected[1, 0, 0] = math.pi / 4.0
            expected[1, 1, 0] = -3.0 * math.pi / 4.0
            yield (Case('apparent-scaled-halfspace-' + label + '-' + tag,
                        {'z': z}, {'omega': s, 'mu': s}), expected)
        scale = big * ratio_big
        z = _z_from_modes(np.array([scale * (1.0 + 1.0j)]),
                          np.array([-scale * (1.0 + 1.0j)]), dt)
        expected = np.empty((2, 2, 1), dtype=dt)
        expected[0, :, 0] = 2.0 * ratio_big * ratio_big
        expected[1, 0, 0] = math.pi / 4.0
        expected[1, 1, 0] = -3.0 * math.pi / 4.0
        yield (Case('apparent-scaled-overflow-den-' + tag,
                    {'z': z}, {'omega': big, 'mu': big}), expected)
        tiny = 1.0 / tiny  # The small denominator uses the reciprocal scale.
        scale = tiny * ratio_tiny
        z = _z_from_modes(np.array([scale * (1.0 + 1.0j)]),
                          np.array([-scale * (1.0 + 1.0j)]), dt)
        expected = np.empty((2, 2, 1), dtype=dt)
        expected[0, :, 0] = 2.0 * ratio_tiny * ratio_tiny
        expected[1, 0, 0] = math.pi / 4.0
        expected[1, 1, 0] = -3.0 * math.pi / 4.0
        yield (Case('apparent-scaled-underflow-den-' + tag,
                    {'z': z}, {'omega': tiny, 'mu': tiny}), expected)


def _signed_zero_checks():
    for dt in (np.float32, np.float64):
        tag = np.dtype(dt).name
        n = 8
        z = np.zeros((2, 2, 2, n), dtype=dt)
        rx = np.array([0.0, -0.0, 0.0, -0.0, -2.0, -2.0, 2.0, 2.0], dtype=dt)
        ix = np.array([0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0], dtype=dt)
        ry = np.array([0.0, -0.0, 0.0, -0.0, -3.0, -3.0, 3.0, 3.0], dtype=dt)
        iy = np.array([0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0], dtype=dt)
        z[0, 0, 1] = rx
        z[1, 0, 1] = ix
        z[0, 1, 0] = ry
        z[1, 1, 0] = iy
        expected = np.empty((2, 2, n), dtype=dt)
        for mode, (row, col) in enumerate(((0, 1), (1, 0))):
            xr = z[0, row, col].astype(np.float64)
            xi = z[1, row, col].astype(np.float64)
            expected[0, mode] = (xr * xr + xi * xi) / 1.0
            for idx in range(n):
                expected[1, mode, idx] = (
                    0.0 if (xr[idx] == 0.0 and xi[idx] == 0.0)
                    else math.atan2(xi[idx], xr[idx]))
        yield Case('apparent-signed-zero-' + tag, {'z': z},
                   {'omega': 2.0, 'mu': 0.5}), expected


class OperatorTest(unittest.TestCase):
    def test_metadata_and_implementations(self):
        self.assertEqual(len(cases.CASES), 3)
        self.assertEqual(cases.CASES, [(4096,), (32768,), (262144,)])
        self.assertEqual(len(cases.SMALL), 3)
        self.assertEqual(cases.DTYPES, ('float32', 'float64'))
        self.assertIsInstance(cases.PARAMS, dict)
        json.dumps(cases.PARAMS)
        self.assertIn(OP, list_operators('geophysics'))
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        self.assertIn('cuda_b256', list_implementations(OP, 'cuda'))
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'numpy_roll')

    def test_physical_checks_numpy(self):
        for impl in ('default', 'numpy_roll'):
            f = get_operator(OP, 'numpy', impl)
            count = 0
            for case, expected in physical_checks():
                count += 1
                with self.subTest(case=case.name, impl=impl):
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, expected)
                    _assert_close(self, out, cpu_reference(case.arrays, case.params))
            self.assertGreater(count, 0)

    def test_shapes_and_oracle_numpy(self):
        shapes = list(cases.SMALL) + [(2,), (33,), (259,)] + list(cases.CASES)
        for dtype in cases.DTYPES:
            f = get_operator(OP, 'numpy')
            f_roll = get_operator(OP, 'numpy', 'numpy_roll')
            for index, shape in enumerate(shapes):
                case = cases.make(shape, dtype, SEEDS[index % 3] + index, None)
                with self.subTest(shape=shape, dtype=dtype):
                    self.assertIsInstance(case, Case)
                    self.assertEqual(set(case.arrays), {'z'})
                    self.assertEqual(case.params, cases.PARAMS)
                    before = case.arrays['z'].tobytes()
                    out = f(**case.arrays, **case.params)
                    explicit = f_roll(**case.arrays, **case.params)
                    ref = cpu_reference(case.arrays, case.params)
                    self.assertEqual(out.shape, (2, 2, shape[0]))
                    self.assertTrue(out.flags.c_contiguous)
                    _assert_close(self, out, ref)
                    _assert_close(self, explicit, ref)
                    self.assertEqual(case.arrays['z'].tobytes(), before)
                    self.assertFalse(np.shares_memory(out, case.arrays['z']))

    def test_physics_invariants_numpy(self):
        f = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            dt = np.dtype(dtype)
            case = cases.make((65,), dtype, 810, {'omega': 2.3, 'mu': 1.7})
            base = f(**case.arrays, **case.params)
            # Doubling omega or mu halves rho_a and leaves phi unchanged.
            for key in ('omega', 'mu'):
                p2 = dict(case.params)
                p2[key] *= 2.0
                out = f(**case.arrays, **p2)
                self.assertTrue(np.allclose(out[0], base[0] * 0.5, rtol=_tol(dt), atol=_tol(dt)))
                self.assertTrue(np.allclose(out[1], base[1], rtol=_tol(dt), atol=_tol(dt)))
            # Conjugation leaves rho_a fixed and negates phase (away from branch).
            z_conj = case.arrays['z'].copy()
            z_conj[1] *= -1.0
            out_conj = f(z=z_conj, **case.params)
            self.assertTrue(np.allclose(out_conj[0], base[0], rtol=_tol(dt), atol=_tol(dt)))
            self.assertTrue(np.allclose(out_conj[1], -base[1], rtol=_tol(dt), atol=_tol(dt)))
            # Complex scaling by c scales rho_a by |c|^2 and shifts phase by arg(c) mod 2pi.
            c = 1.3 - 0.7j
            zin = case.arrays['z'].astype(np.float64)
            z_scaled = np.empty_like(case.arrays['z'])
            z_scaled[0] = (c.real * zin[0] - c.imag * zin[1]).astype(dt)
            z_scaled[1] = (c.real * zin[1] + c.imag * zin[0]).astype(dt)
            out_scaled = f(z=z_scaled, **case.params)
            phi_expected = base[1].astype(np.float64) + math.atan2(c.imag, c.real)
            self.assertTrue(np.allclose(out_scaled[0], base[0] * (abs(c) ** 2), rtol=_tol(dt), atol=_tol(dt)))
            dphi = out_scaled[1].astype(np.float64) - phi_expected
            dphi = np.arctan2(np.sin(dphi), np.cos(dphi))
            self.assertTrue(np.all(np.abs(dphi) <= _tol(dt) * 4))
            # Diagonal entries do not affect output at all.
            z_diag = case.arrays['z'].copy()
            z_diag[0, 0, 0] = 1e4
            z_diag[1, 0, 0] = -1e4
            z_diag[0, 1, 1] = 7e3
            z_diag[1, 1, 1] = -9e3
            out_diag = f(z=z_diag, **case.params)
            np.testing.assert_array_equal(out_diag, base)

    def test_case_builder_contract(self):
        for dtype in cases.DTYPES:
            case = cases.make((13,), dtype, 55, {'omega': 5.0})
            self.assertEqual(case.params['omega'], 5.0)
            self.assertEqual(case.params['mu'], cases.PARAMS['mu'])
            case_default = cases.make((13,), dtype, 55)
            self.assertEqual(case_default.params, cases.PARAMS)
            with self.assertRaises(ValueError):
                cases.make((0,), dtype, 1, None)
            with self.assertRaises(ValueError):
                cases.make((4, 5), dtype, 1, None)
            with self.assertRaises(ValueError):
                cases.make((4,), 'complex64', 1, None)

    def test_contract_numpy(self):
        f = get_operator(OP, 'numpy')
        case = cases.make((23,), 'float32', 91, None)
        arrays, params = case.arrays, case.params
        out = f(**arrays, **params)
        self.assertIsInstance(out, np.ndarray)
        for bad in _common_bad_array_variants(arrays['z']):
            with self.assertRaises((TypeError, ValueError)):
                f(z=bad, **params)
        other = np.float64 if arrays['z'].dtype == np.float32 else np.float32
        z_other = arrays['z'].astype(other)
        out_other = f(z=z_other, **params)
        self.assertEqual(out_other.dtype, np.dtype(other))
        _assert_close(self, out_other, cpu_reference({'z': z_other}, params))
        bad_scalars = (0, -0.1, np.nan, np.inf, -np.inf, True, False,
                       np.bool_(True), '2.0', 1 + 0j, None, 1e-99)
        for scalar in ('omega', 'mu'):
            for value in bad_scalars:
                p = dict(params)
                p[scalar] = value
                with self.subTest(scalar=scalar, value=value):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, **p)
        with self.assertRaises((TypeError, ValueError)):
            f(**arrays, **params, backend='missing')
        with self.assertRaises((TypeError, ValueError)):
            f(**arrays, **params, implementation='missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_both_precisions_and_stream(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in cases.DTYPES:
            tol = _tol(dtype)
            for case, expected in physical_checks():
                if case.arrays['z'].dtype != np.dtype(dtype):
                    continue
                device = {'z': cp.asarray(case.arrays['z'])}
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    got = f(**device, **case.params)
                    got_explicit = f_explicit(**device, **case.params)
                stream.synchronize()
                with self.subTest(check=case.name, dtype=dtype):
                    _assert_close(self, cp.asnumpy(got), expected)
                    _assert_close(self, cp.asnumpy(got_explicit), expected)
            shapes = list(cases.SMALL) + [(2,), (33,), (259,)] + list(cases.CASES)
            for index, shape in enumerate(shapes):
                case = cases.make(shape, dtype, SEEDS[index % 3] + 100 + index, None)
                host_z = case.arrays['z']
                before = host_z.copy()
                expected = cpu_reference(case.arrays, case.params)
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    dz = cp.asarray(host_z)
                    out = f(z=dz, **case.params)
                    out_explicit = f_explicit(z=dz, **case.params)
                stream.synchronize()
                with self.subTest(shape=shape, dtype=dtype):
                    _assert_close(self, cp.asnumpy(out), expected)
                    _assert_close(self, cp.asnumpy(out_explicit), expected)
                    self.assertFalse(cp.may_share_memory(out, dz))
                    np.testing.assert_array_equal(cp.asnumpy(dz), before)
            # Non-default stream and invalid metadata on CUDA.
            case = cases.make((129,), dtype, 999, None)
            dz = cp.asarray(case.arrays['z'])
            stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                out = f(z=dz, **case.params)
            stream.synchronize()
            _assert_close(self, cp.asnumpy(out), cpu_reference(case.arrays, case.params))
            with self.assertRaises((TypeError, ValueError)):
                f(z=case.arrays['z'], **case.params)
            with self.assertRaises((TypeError, ValueError)):
                f(z=dz[..., ::-1], **case.params)
            other_dtype = np.float64 if dtype == 'float32' else np.float32
            host_other = case.arrays['z'].astype(other_dtype)
            other_stream = cp.cuda.Stream(non_blocking=True)
            with other_stream:
                dz_other = cp.asarray(host_other)
                out_other = f(z=dz_other, **case.params)
            other_stream.synchronize()
            _assert_close(self, cp.asnumpy(out_other),
                          cpu_reference({'z': host_other}, case.params))
            for scalar in ('omega', 'mu'):
                for bad in (0, -1, np.nan, np.inf, True):
                    p = dict(case.params)
                    p[scalar] = bad
                    with self.assertRaises((TypeError, ValueError)):
                        f(z=dz, **p)
            self.assertEqual(tol, _tol(dtype))

    def test_scaled_analytic_extremes_numpy(self):
        f = get_operator(OP, 'numpy')
        f_roll = get_operator(OP, 'numpy', 'numpy_roll')
        for dtype in cases.DTYPES:
            for case, expected in _scaled_analytic_checks():
                if case.arrays['z'].dtype != np.dtype(dtype):
                    continue
                with self.subTest(case=case.name, impl='default'):
                    _assert_close(self, f(**case.arrays, **case.params), expected)
                with self.subTest(case=case.name, impl='numpy_roll'):
                    _assert_close(self, f_roll(**case.arrays, **case.params), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_scaled_analytic_extremes_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in cases.DTYPES:
            for case, expected in _scaled_analytic_checks():
                if case.arrays['z'].dtype != np.dtype(dtype):
                    continue
                dz = cp.asarray(case.arrays['z'])
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    out = f(z=dz, **case.params)
                    out_explicit = f_explicit(z=dz, **case.params)
                stream.synchronize()
                with self.subTest(case=case.name, dtype=dtype):
                    _assert_close(self, cp.asnumpy(out), expected)
                    _assert_close(self, cp.asnumpy(out_explicit), expected)

    def test_invalid_inputs_regression_numpy(self):
        f = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            case = cases.make((17,), dtype, 91, None)
            arrays, params = case.arrays, case.params
            n = arrays['z'].shape[-1]
            extra_bad = (
                np.zeros((2, 2, 2, 0), dtype=dtype),
                np.zeros((2, 2, 1, n), dtype=dtype),
                np.zeros((2, 2, 3, n), dtype=dtype),
                np.zeros((2, 2, n), dtype=dtype),
                np.zeros((2, 2, 2, n),
                         dtype=np.complex128 if dtype == 'float32' else np.complex64),
            )
            for bad in _common_bad_array_variants(arrays['z']) + extra_bad:
                with self.subTest(dtype=dtype, bad=type(bad).__name__):
                    with self.assertRaises((TypeError, ValueError)):
                        f(z=bad, **params)
            bad_scalars = (0, -0.0, -1, np.nan, np.inf, -np.inf,
                           True, False, np.bool_(True), np.bool_(False),
                           '2.0', 1 + 0j, None)
            if dtype == 'float32':
                bad_scalars += (1e-99,)
            for scalar in ('omega', 'mu'):
                for value in bad_scalars:
                    p = dict(params)
                    p[scalar] = value
                    with self.subTest(dtype=dtype, scalar=scalar, value=repr(value)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**arrays, **p)
            with self.assertRaises((TypeError, ValueError)):
                f(**arrays, **params, backend='missing')
            with self.assertRaises((TypeError, ValueError)):
                f(**arrays, **params, implementation='missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_invalid_inputs_regression_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        for dtype in cases.DTYPES:
            case = cases.make((17,), dtype, 91, None)
            host_z = case.arrays['z']
            params = case.params
            dz = cp.asarray(host_z)
            bad_arrays = (
                dz[..., ::-1],
                dz.astype(np.int32),
                dz.astype(np.float16),
                dz[None, ...],
                dz.reshape(-1),
                dz[:1],
                dz[..., :0],
                cp.zeros((2, 2, 1, host_z.shape[-1]), dtype=host_z.dtype),
                cp.zeros((2, 2, host_z.shape[-1]), dtype=host_z.dtype),
                cp.zeros((2, 2, 2, 0), dtype=host_z.dtype),
                host_z,
                None,
            )
            for bad in bad_arrays:
                with self.subTest(dtype=dtype, bad=type(bad).__name__):
                    with self.assertRaises((TypeError, ValueError)):
                        f(z=bad, **params)
            bad_scalars = (0, -0.0, -1, np.nan, np.inf, -np.inf,
                           True, False, np.bool_(True), np.bool_(False),
                           '2.0', 1 + 0j, None)
            if dtype == 'float32':
                bad_scalars += (1e-99,)
            for scalar in ('omega', 'mu'):
                for value in bad_scalars:
                    p = dict(params)
                    p[scalar] = value
                    with self.subTest(dtype=dtype, scalar=scalar, value=repr(value)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(z=dz, **p)
            with self.assertRaises((TypeError, ValueError)):
                f(z=dz, **params, backend='missing')
            with self.assertRaises((TypeError, ValueError)):
                f(z=dz, **params, implementation='missing')

    def test_signed_zero_branches_numpy(self):
        f = get_operator(OP, 'numpy')
        for case, expected in _signed_zero_checks():
            with self.subTest(case=case.name):
                out = f(**case.arrays, **case.params)
                _assert_close(self, out, expected)
                self.assertFalse(np.signbit(out[1, :, :4]).any())

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_signed_zero_branches_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        for case, expected in _signed_zero_checks():
            dz = cp.asarray(case.arrays['z'])
            out = cp.asnumpy(f(z=dz, **case.params))
            with self.subTest(case=case.name):
                _assert_close(self, out, expected)
                self.assertFalse(np.signbit(out[1, :, :4]).any())


if __name__ == '__main__':
    unittest.main()
