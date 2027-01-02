"""Independent vectorized oracle, physical checks and contract tests for geophysics.impedance_tensor."""
import json
import math
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels.registry import get_operator, list_implementations, list_operators

try:
    from emkernels.test.geophysics import case_impedance_tensor as cases
except ImportError:
    import case_impedance_tensor as cases

OP = 'geophysics.impedance_tensor'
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
    other = np.float64 if value.dtype == np.float32 else np.float32
    return (
        value.astype(np.int32),
        value.astype(np.float16),
        value.astype(np.complex64),
        value.astype(other),
        value[..., ::-1],
        value[..., :0],
        value[None, ...],
        value.reshape(-1),
        value[:1],
        _unaligned_like(value),
        None,
        1.0,
    )


def _to_complex_matrix(arr):
    # arr: (2,2,2,N) [re/im][pol][comp][site] -> complex128 (N, comp, pol).
    c = arr[0].astype(np.complex128) + 1j * arr[1].astype(np.complex128)
    return np.transpose(c, (2, 1, 0))


def _from_complex_matrix(mat, dtype):
    # mat: (N, comp, pol) complex128 -> planar (2,2,2,N) [re/im][pol][comp][site].
    c = np.transpose(mat, (2, 1, 0))
    out = np.empty((2, 2, 2, mat.shape[0]), dtype=dtype)
    out[0] = c.real
    out[1] = c.imag
    return np.ascontiguousarray(out, dtype=dtype)


def _pack_z_matrix(zmat, dtype):
    # zmat: (N, row, col) -> z planar (2,2,2,N) [re/im][row][col][site].
    c = np.transpose(zmat, (1, 2, 0))
    out = np.empty((2, 2, 2, zmat.shape[0]), dtype=dtype)
    out[0] = c.real
    out[1] = c.imag
    return np.ascontiguousarray(out, dtype=dtype)


def cpu_reference(arrays, params):
    """Independent vectorized complex128 matrix oracle cast to input dtype."""
    dtype = arrays['e'].dtype
    em = _to_complex_matrix(np.asarray(arrays['e'], dtype=np.float64))
    hm = _to_complex_matrix(np.asarray(arrays['h'], dtype=np.float64))
    # Z = E H^{-1}: solve H^T Z^T = E^T in complex128.
    zm = np.linalg.solve(np.swapaxes(hm, 1, 2), np.swapaxes(em, 1, 2))
    zm = np.swapaxes(zm, 1, 2)
    return _pack_z_matrix(zm, dtype)


def _z_expected(zmat, dtype):
    return _pack_z_matrix(np.asarray(zmat, dtype=np.complex128), dtype)


def physical_checks():
    """Analytic 1D response, identity-H, and general asymmetric cases."""
    for dt in (np.float32, np.float64):
        tag = np.dtype(dt).name
        # Section 2.2: H = I, Z = [[2+i, 3], [4i, 5-i]].
        zmat = np.array([[[2.0 + 1j, 3.0 + 0j], [4j, 5.0 - 1j]]], dtype=np.complex128)
        hmat = np.broadcast_to(np.eye(2, dtype=np.complex128), (1, 2, 2)).copy()
        emat = np.matmul(zmat, hmat)
        yield (Case('imp-identity-h-' + tag,
                    {'e': _from_complex_matrix(emat, dt), 'h': _from_complex_matrix(hmat, dt)},
                    {}),
               _z_expected(zmat, dt))

        # 1D half-space Z = [[0, Z0], [-Z0, 0]] with Z0 phase +pi/4, general complex H.
        omega, mu, rho = 5.0, 4.0 * math.pi * 1.0e-7, 100.0
        z0 = math.sqrt(omega * mu * rho) * np.exp(1j * math.pi / 4.0)
        z_true = np.array([[0.0, z0], [-z0, 0.0]], dtype=np.complex128)
        hmat = np.array([
            [[1.0 + 0.3j, 0.2 - 0.4j], [0.1 + 0.2j, -1.2 + 0.5j]],
            [[0.7 - 0.1j, -0.3 + 0.2j], [0.2 - 0.5j, 1.1 + 0.4j]],
            [[1.1 + 0.2j, 0.4 + 0.1j], [-0.2 + 0.3j, 0.9 - 0.6j]],
        ], dtype=np.complex128)
        emat = np.matmul(np.broadcast_to(z_true, (3, 2, 2)), hmat)
        yield (Case('imp-halfspace-sign-phase-' + tag,
                    {'e': _from_complex_matrix(emat, dt), 'h': _from_complex_matrix(hmat, dt)},
                    {}),
               _z_expected(np.broadcast_to(z_true, (3, 2, 2)), dt))

        # General non-symmetric Z and zero E = 0 with well-conditioned non-diagonal H.
        z_gen = np.array([
            [[1.2 - 0.7j, -2.5 + 0.4j], [0.8 + 1.1j, -0.3 - 0.2j]],
            [[0.0, 0.0], [0.0, 0.0]],
        ], dtype=np.complex128)
        h_gen = np.array([
            [[2.0 + 0.5j, 0.3 - 0.2j], [-0.4 + 0.1j, 1.5 - 0.7j]],
            [[1.2 - 0.3j, -0.6 + 0.4j], [0.5 + 0.2j, 1.8 + 0.6j]],
        ], dtype=np.complex128)
        emat = np.matmul(z_gen, h_gen)
        yield (Case('imp-general-and-zero-e-' + tag,
                    {'e': _from_complex_matrix(emat, dt), 'h': _from_complex_matrix(h_gen, dt)},
                    {}),
               _z_expected(z_gen, dt))


def _scaled_analytic_case(dtype, scale):
    z_base = np.array([
        [[0.5 + 0.25j, -0.75 + 0.5j], [1.25 - 0.5j, 0.25 + 0.75j]],
        [[2.0 + 1.0j, 3.0 + 0.0j], [0.0 + 4.0j, 5.0 - 1.0j]],
        [[complex(0.0, 0.0), complex(-0.0, 0.0)],
         [complex(0.0, -0.0), complex(-0.0, -0.0)]],
    ], dtype=np.complex128)
    h_base = np.array([
        [[1.0 + 0.5j, -0.25 + 0.25j], [0.125 - 0.25j, 0.75 + 0.5j]],
        [[1.5 - 0.25j, 0.25 + 0.125j], [-0.5 + 0.25j, 1.0 - 0.5j]],
        [[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0 + 0.0j]],
    ], dtype=np.complex128)
    e_base = np.matmul(z_base, h_base)
    dt = np.dtype(dtype)
    return (_from_complex_matrix(e_base * scale, dt),
            _from_complex_matrix(h_base * scale, dt),
            _z_expected(z_base, dt))


def _signed_zero_cases(dtype):
    dt = np.dtype(dtype)
    z_sz = np.array([[[1.0 + 2.0j, complex(-0.0, 0.0)],
                      [complex(0.0, -0.0), -3.0 + 4.0j]]], dtype=np.complex128)
    h_sz_id = np.array([[[1.0 + 0.0j, complex(-0.0, -0.0)],
                         [complex(-0.0, 0.0), 1.0 + 0.0j]]], dtype=np.complex128)
    z_gen = np.array([[[0.75 - 1.25j, 2.0 + 0.5j],
                       [-1.5 + 0.25j, 1.25 - 0.75j]]], dtype=np.complex128)
    h_det_real = np.array([[[complex(-0.0, 0.0), 1.0 + 0.0j],
                            [-1.0 - 0.0j, complex(0.0, -0.0)]]], dtype=np.complex128)
    h_det_imag = np.array([[[complex(0.0, 0.0), complex(0.0, 1.0)],
                            [complex(0.0, 1.0), complex(-0.0, -0.0)]]], dtype=np.complex128)
    h_well = np.array([[[1.0 + 0.5j, -0.25 + 0.25j],
                        [0.125 - 0.25j, 0.75 + 0.5j]]], dtype=np.complex128)
    e_zero = np.array([[[complex(-0.0, -0.0), complex(0.0, -0.0)],
                        [complex(-0.0, 0.0), complex(0.0, 0.0)]]], dtype=np.complex128)
    packed = (
        (np.matmul(z_sz, h_sz_id), h_sz_id, z_sz),
        (np.matmul(z_gen, h_det_real), h_det_real, z_gen),
        (np.matmul(z_gen, h_det_imag), h_det_imag, z_gen),
        (e_zero, h_well, np.zeros((1, 2, 2), dtype=np.complex128)),
    )
    return [(_from_complex_matrix(e, dt), _from_complex_matrix(h, dt),
             _z_expected(z, dt)) for e, h, z in packed]


_ADVERSARIAL_SCALES = {
    np.dtype('float32'): (2.0 ** 70, 2.0 ** -70, 1.0e20, 1.0e-20),
    np.dtype('float64'): (2.0 ** 600, 2.0 ** -600, 1.0e200, 1.0e-200),
}


class OperatorTest(unittest.TestCase):
    def test_metadata_and_implementations(self):
        self.assertEqual(cases.CASES, [(4096,), (32768,), (262144,)])
        self.assertEqual(len(cases.SMALL), 3)
        self.assertEqual(cases.DTYPES, ('float32', 'float64'))
        self.assertEqual(cases.PARAMS, {})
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
                    self.assertEqual(set(case.arrays), {'e', 'h'})
                    self.assertEqual(case.params, {})
                    before = {k: v.tobytes() for k, v in case.arrays.items()}
                    out = f(**case.arrays, **case.params)
                    explicit = f_roll(**case.arrays, **case.params)
                    ref = cpu_reference(case.arrays, case.params)
                    self.assertEqual(out.shape, (2, 2, 2, shape[0]))
                    self.assertTrue(out.flags.c_contiguous)
                    _assert_close(self, out, ref)
                    _assert_close(self, explicit, ref)
                    for key, value in case.arrays.items():
                        self.assertEqual(value.tobytes(), before[key])
                        self.assertFalse(np.shares_memory(out, value))

    def test_physics_invariants_numpy(self):
        f = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            dt = np.dtype(dtype)
            case = cases.make((19,), dtype, 1234, None)
            hm = _to_complex_matrix(case.arrays['h'])
            em = _to_complex_matrix(case.arrays['e'])
            base = f(**case.arrays)
            # E and H right-multiplied by invertible complex C (new basis combinations of polarizations).
            c_mix = np.array([[1.2 + 0.3j, 0.4 - 0.2j], [-0.5 + 0.1j, 0.9 - 0.3j]], dtype=np.complex128)
            hm2 = np.matmul(hm, c_mix)
            em2 = np.matmul(em, c_mix)
            conds = np.linalg.cond(hm2)
            self.assertLess(float(np.max(conds)), 50.0)
            out_mix = f(e=_from_complex_matrix(em2, dt), h=_from_complex_matrix(hm2, dt))
            _assert_close(self, out_mix, base)
            # Real orthogonal coordinate rotation: H' = R H, E' = R E -> Z' = R Z R^T.
            theta = 0.37
            rot = np.array([[math.cos(theta), -math.sin(theta)],
                            [math.sin(theta), math.cos(theta)]], dtype=np.float64)
            hm_r = np.einsum('ab,nbc->nac', rot, hm)
            em_r = np.einsum('ab,nbc->nac', rot, em)
            z_ref = np.matmul(np.matmul(rot, np.matmul(em, np.linalg.inv(hm))), rot.T)
            out_rot = f(e=_from_complex_matrix(em_r, dt), h=_from_complex_matrix(hm_r, dt))
            _assert_close(self, out_rot, _z_expected(z_ref, dt))
            # Linearity in E with fixed H: E' = 2 E gives Z' = 2 Z.
            out_lin = f(e=_from_complex_matrix(2.0 * em, dt), h=case.arrays['h'])
            _assert_close(self, out_lin, _z_expected(2.0 * np.matmul(em, np.linalg.inv(hm)), dt))
            self.assertTrue(np.isfinite(base).all())

    def test_case_builder_contract(self):
        for dtype in cases.DTYPES:
            case = cases.make((13,), dtype, 55, {})
            self.assertIsInstance(case, Case)
            self.assertEqual(case.params, {})
            self.assertTrue(np.isfinite(case.arrays['h']).all())
            # Well-conditioned H guarantee of the generator.
            hm = _to_complex_matrix(case.arrays['h'])
            self.assertLess(float(np.max(np.linalg.cond(hm))), 20.0)
            with self.assertRaises(ValueError):
                cases.make((0,), dtype, 1, None)
            with self.assertRaises(ValueError):
                cases.make((4, 5), dtype, 1, None)
            with self.assertRaises(ValueError):
                cases.make((4,), 'complex128', 1, None)

    def test_contract_numpy(self):
        f = get_operator(OP, 'numpy')
        case = cases.make((23,), 'float32', 91, None)
        arrays = case.arrays
        out = f(**arrays)
        self.assertIsInstance(out, np.ndarray)
        for key in ('e', 'h'):
            for bad in _common_bad_array_variants(arrays[key]):
                modified = dict(arrays)
                modified[key] = bad
                with self.subTest(key=key, bad_shape=np.shape(bad)):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**modified)
        with self.assertRaises((TypeError, ValueError)):
            f(e=arrays['e'], h=arrays['e'][..., :11])
        with self.assertRaises((TypeError, ValueError)):
            f(**arrays, backend='missing')
        with self.assertRaises((TypeError, ValueError)):
            f(**arrays, implementation='missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_both_precisions_and_stream(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in cases.DTYPES:
            for case, expected in physical_checks():
                if case.arrays['e'].dtype != np.dtype(dtype):
                    continue
                device = {k: cp.asarray(v) for k, v in case.arrays.items()}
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
                before = {k: v.copy() for k, v in case.arrays.items()}
                expected = cpu_reference(case.arrays, case.params)
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    dev = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    out = f(**dev, **case.params)
                    out_explicit = f_explicit(**dev, **case.params)
                stream.synchronize()
                with self.subTest(shape=shape, dtype=dtype):
                    _assert_close(self, cp.asnumpy(out), expected)
                    _assert_close(self, cp.asnumpy(out_explicit), expected)
                    for key, value in dev.items():
                        self.assertFalse(cp.may_share_memory(out, value))
                        np.testing.assert_array_equal(cp.asnumpy(value), before[key])
            case = cases.make((129,), dtype, 999, None)
            dev = {k: cp.asarray(v) for k, v in case.arrays.items()}
            stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                out = f(**dev, **case.params)
            stream.synchronize()
            _assert_close(self, cp.asnumpy(out), cpu_reference(case.arrays, case.params))
            with self.assertRaises((TypeError, ValueError)):
                f(**case.arrays, **case.params)
            bad = dict(dev)
            bad['h'] = dev['h'][..., ::-1]
            with self.assertRaises((TypeError, ValueError)):
                f(**bad, **case.params)
            bad = dict(dev)
            bad['e'] = dev['e'].astype(cp.float64 if dtype == 'float32' else cp.float32)
            with self.assertRaises((TypeError, ValueError)):
                f(**bad, **case.params)


    def test_invalid_inputs_contract_numpy(self):
        f = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            case = cases.make((17,), dtype, 20270102, None)
            arrays = case.arrays
            for key in ('e', 'h'):
                value = arrays[key]
                variants = _common_bad_array_variants(value) + (value.astype(np.bool_),)
                for bad in variants:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=dtype, key=key, bad=type(bad).__name__):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified)
            for e_bad, h_bad in ((arrays['e'][..., :7], arrays['h']),
                                 (arrays['e'], arrays['h'][..., :7])):
                with self.assertRaises((TypeError, ValueError)):
                    f(e=e_bad, h=h_bad)
            with self.assertRaises((TypeError, ValueError)):
                f(**arrays, backend='missing')
            with self.assertRaises((TypeError, ValueError)):
                f(**arrays, implementation='missing')
            with self.assertRaises(ValueError):
                get_operator(OP, 'numpy', 'missing')

    def test_adversarial_scaled_analytic_numpy(self):
        f = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            for scale in _ADVERSARIAL_SCALES[np.dtype(dtype)]:
                e, h, expected = _scaled_analytic_case(dtype, scale)
                with self.subTest(dtype=dtype, scale=scale):
                    out = f(e=e, h=h)
                    _assert_close(self, out, expected)
                    _assert_close(self, out, cpu_reference({'e': e, 'h': h}, {}))

    def test_signed_zero_cases_numpy(self):
        f = get_operator(OP, 'numpy')
        for dtype in cases.DTYPES:
            for index, (e, h, expected) in enumerate(_signed_zero_cases(dtype)):
                with self.subTest(dtype=dtype, index=index):
                    out = f(e=e, h=h)
                    _assert_close(self, out, expected)
                    if index == 3:
                        self.assertTrue((out == 0).all())

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_invalid_inputs_contract_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        for dtype in cases.DTYPES:
            case = cases.make((17,), dtype, 20270103, None)
            dev = {k: cp.asarray(v) for k, v in case.arrays.items()}
            with self.assertRaises((TypeError, ValueError)):
                f(**case.arrays)
            with self.assertRaises((TypeError, ValueError)):
                f(**dev, backend='missing')
            with self.assertRaises((TypeError, ValueError)):
                f(**dev, implementation='missing')
            with self.assertRaises(ValueError):
                get_operator(OP, 'cuda', 'missing')
            for key in ('e', 'h'):
                value = dev[key]
                other = cp.float64 if value.dtype == np.dtype('float32') else cp.float32
                raw = cp.empty(value.nbytes + 1, dtype=cp.uint8)
                unaligned = raw[1:].view(value.dtype).reshape(value.shape)
                unaligned[...] = value
                self.assertNotEqual(int(unaligned.data.ptr % unaligned.itemsize), 0)
                variants = (
                    value.astype(cp.int32),
                    value.astype(cp.float16),
                    value.astype(cp.complex64),
                    value.astype(other),
                    value[..., ::-1],
                    value[..., :0],
                    value[None, ...],
                    value.reshape(-1),
                    value[:1],
                    unaligned,
                    None,
                    1.0,
                )
                for bad in variants:
                    modified = dict(dev)
                    modified[key] = bad
                    with self.subTest(dtype=dtype, key=key, bad=type(bad).__name__):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified)
            for e_bad, h_bad in ((dev['e'][..., :7], dev['h']),
                                 (dev['e'], dev['h'][..., :7])):
                with self.assertRaises((TypeError, ValueError)):
                    f(e=e_bad, h=h_bad)
            if cp.cuda.runtime.getDeviceCount() > 1:
                current = cp.cuda.Device().id
                other_id = 1 if current == 0 else 0
                with cp.cuda.Device(other_id):
                    wrong_device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                with self.assertRaises((TypeError, ValueError)):
                    f(**wrong_device)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_adversarial_scaled_analytic_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in cases.DTYPES:
            for scale in _ADVERSARIAL_SCALES[np.dtype(dtype)]:
                e_np, h_np, expected = _scaled_analytic_case(dtype, scale)
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    e_dev = cp.asarray(e_np)
                    h_dev = cp.asarray(h_np)
                    out = f(e=e_dev, h=h_dev)
                    out_explicit = f_explicit(e=e_dev, h=h_dev)
                stream.synchronize()
                with self.subTest(dtype=dtype, scale=scale):
                    _assert_close(self, cp.asnumpy(out), expected)
                    _assert_close(self, cp.asnumpy(out_explicit), expected)
                    _assert_close(self, cp.asnumpy(out),
                                  cpu_reference({'e': e_np, 'h': h_np}, {}))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_signed_zero_cases_cuda(self):
        import cupy as cp
        f = get_operator(OP, 'cuda')
        for dtype in cases.DTYPES:
            for index, (e_np, h_np, expected) in enumerate(_signed_zero_cases(dtype)):
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    e_dev = cp.asarray(e_np)
                    h_dev = cp.asarray(h_np)
                    out = f(e=e_dev, h=h_dev)
                stream.synchronize()
                got = cp.asnumpy(out)
                with self.subTest(dtype=dtype, index=index):
                    _assert_close(self, got, expected)
                    if index == 3:
                        self.assertTrue((got == 0).all())

if __name__ == '__main__':
    unittest.main()
