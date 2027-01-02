"""Independent reference, physical checks and API tests for near_to_far_field."""
import json
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations
from emkernels.workloads import Case
from .case_near_to_far_field import CASES, DTYPES, PARAMS, SMALL, make

OP = 'postprocess.near_to_far_field'


def _split_planes_to_complex(planes):
    return (np.asarray(planes[0], dtype=np.float64) +
            1j * np.asarray(planes[1], dtype=np.float64))


def _complex_to_split(components, dtype):
    components = np.asarray(components, dtype=np.complex128)
    out = np.empty((2,) + components.shape, dtype=dtype)
    out[0] = components.real
    out[1] = components.imag
    return out


def cpu_reference(arrays, params):
    """Independent complex128/float64 vectorized oracle cast to output dtype."""
    dtype = np.dtype(arrays['e'].dtype)
    out_dtype = dtype
    e = _split_planes_to_complex(arrays['e'])
    h = _split_planes_to_complex(arrays['h'])
    normal = np.asarray(arrays['normal'], dtype=np.float64)
    pos = np.asarray(arrays['position'], dtype=np.float64)
    weight = np.asarray(arrays['weight'], dtype=np.float64)
    theta = np.asarray(arrays['theta'], dtype=np.float64)
    phi = np.asarray(arrays['phi'], dtype=np.float64)
    k = float(params['k'])
    eta = float(params['eta'])

    nx, ny, nz = normal[0], normal[1], normal[2]
    jx = ny * h[2] - nz * h[1]
    jy = nz * h[0] - nx * h[2]
    jz = nx * h[1] - ny * h[0]
    mx = -(ny * e[2] - nz * e[1])
    my = -(nz * e[0] - nx * e[2])
    mz = -(nx * e[1] - ny * e[0])

    k_count = theta.shape[0]
    out = np.empty((2, k_count), dtype=np.complex128)
    prefactor = -1j * k / (4.0 * np.pi)
    for start in range(0, k_count, 256):
        stop = min(k_count, start + 256)
        th = theta[start:stop]
        ph = phi[start:stop]
        st, ct = np.sin(th), np.cos(th)
        sp, cp = np.sin(ph), np.cos(ph)
        rx, ry, rz = st * cp, st * sp, ct
        tx, ty, tz = ct * cp, ct * sp, -st
        px, py = -sp, cp

        phase = k * (rx[:, None] * pos[0][None, :] +
                     ry[:, None] * pos[1][None, :] +
                     rz[:, None] * pos[2][None, :])
        phasor = weight[None, :] * np.exp(1j * phase)
        n_x = np.sum(phasor * jx[None, :], axis=1)
        n_y = np.sum(phasor * jy[None, :], axis=1)
        n_z = np.sum(phasor * jz[None, :], axis=1)
        l_x = np.sum(phasor * mx[None, :], axis=1)
        l_y = np.sum(phasor * my[None, :], axis=1)
        l_z = np.sum(phasor * mz[None, :], axis=1)

        rdn = rx * n_x + ry * n_y + rz * n_z
        np_x = n_x - rx * rdn
        np_y = n_y - ry * rdn
        np_z = n_z - rz * rdn
        # W = eta * N_perp + L x r_hat
        wx = eta * np_x + (l_y * rz - l_z * ry)
        wy = eta * np_y + (l_z * rx - l_x * rz)
        wz = eta * np_z + (l_x * ry - l_y * rx)
        out[0, start:stop] = prefactor * (wx * tx + wy * ty + wz * tz)
        out[1, start:stop] = prefactor * (wx * px + wy * py)
    return _complex_to_split(out, out_dtype)


def _point_arrays(e_vec, h_vec, pos_vec, n_vec, w, theta, phi, dtype):
    real_dtype = np.dtype(dtype)
    m_count = len(e_vec)
    k_count = len(theta)
    e = np.zeros((2, 3, m_count), dtype=real_dtype)
    h = np.zeros((2, 3, m_count), dtype=real_dtype)
    position = np.zeros((3, m_count), dtype=real_dtype)
    normal = np.zeros((3, m_count), dtype=real_dtype)
    weight = np.full((m_count,), w, dtype=real_dtype)
    for i in range(m_count):
        ev = np.asarray(e_vec[i], dtype=np.complex128)
        hv = np.asarray(h_vec[i], dtype=np.complex128)
        e[0, :, i] = ev.real
        e[1, :, i] = ev.imag
        h[0, :, i] = hv.real
        h[1, :, i] = hv.imag
        position[:, i] = np.asarray(pos_vec[i], dtype=real_dtype)
        normal[:, i] = np.asarray(n_vec[i], dtype=real_dtype)
    th = np.ascontiguousarray(np.asarray(theta, dtype=real_dtype))
    ph = np.ascontiguousarray(np.asarray(phi, dtype=real_dtype))
    arrays = {'e': e, 'h': h, 'position': position, 'normal': normal,
              'weight': weight, 'theta': th, 'phi': ph}
    return arrays, th, ph


def _closed_form_from_arrays(arrays, params):
    """Explicit Python loop over samples for small analytic oracle cases."""
    m_count = arrays['e'].shape[2]
    th = arrays['theta']
    ph = arrays['phi']
    k = float(params['k'])
    eta = float(params['eta'])
    e_all = _split_planes_to_complex(arrays['e'])
    h_all = _split_planes_to_complex(arrays['h'])
    n_th = len(th)
    total_n = np.zeros((n_th, 3), dtype=np.complex128)
    total_l = np.zeros((n_th, 3), dtype=np.complex128)
    for m in range(m_count):
        n_vec = np.asarray(arrays['normal'][:, m], dtype=np.float64)
        e_vec = np.asarray(e_all[:, m], dtype=np.complex128)
        h_vec = np.asarray(h_all[:, m], dtype=np.complex128)
        j_vec = np.cross(n_vec, h_vec)
        m_vec = -np.cross(n_vec, e_vec)
        r_pos = np.asarray(arrays['position'][:, m], dtype=np.float64)
        w_m = float(arrays['weight'][m])
        for j in range(n_th):
            r_hat = np.array([np.sin(th[j]) * np.cos(ph[j]),
                              np.sin(th[j]) * np.sin(ph[j]),
                              np.cos(th[j])], dtype=np.float64)
            phase_m = np.exp(1j * k * float(np.dot(r_hat, r_pos)))
            total_n[j] += w_m * j_vec * phase_m
            total_l[j] += w_m * m_vec * phase_m
    out = np.empty((2, n_th), dtype=np.complex128)
    for j in range(n_th):
        r_hat = np.array([np.sin(th[j]) * np.cos(ph[j]),
                          np.sin(th[j]) * np.sin(ph[j]),
                          np.cos(th[j])], dtype=np.float64)
        t_hat = np.array([np.cos(th[j]) * np.cos(ph[j]),
                          np.cos(th[j]) * np.sin(ph[j]),
                          -np.sin(th[j])], dtype=np.float64)
        p_hat = np.array([-np.sin(ph[j]), np.cos(ph[j]), 0.0], dtype=np.float64)
        e_inf = -(1j * k / (4.0 * np.pi)) * (
            eta * (total_n[j] - r_hat * np.dot(r_hat, total_n[j])) +
            np.cross(total_l[j], r_hat))
        out[0, j] = np.dot(e_inf, t_hat)
        out[1, j] = np.dot(e_inf, p_hat)
    return out


def physical_checks():
    """Analytic current-element, sign, translation, pole and linearity cases."""
    k, eta = 1.7, 377.0
    params = {'k': k, 'eta': eta}
    scenarios = []
    # 1. Confirmed hand-worked example locking sign of -i k/(4 pi), J and M.
    arrays, th, ph = _point_arrays(
        [[1.0 + 0j, 0.0 + 0j, 0.0 + 0j]],
        [[0.0 + 0j, 1.0 + 0j, 0.0 + 0j]],
        [[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 1.0, [0.0], [0.0], np.float64)
    hand_params = {'k': 1.0, 'eta': 1.0}
    hand_expected = np.zeros((2, 1), dtype=np.complex128)
    hand_expected[0, 0] = 1j / (2.0 * np.pi)
    scenarios.append(('hand-einf-plus-i-over-2pi', arrays, hand_params, hand_expected))

    # 2. Pure electric current element J = (-1, 0, 0) * w at origin.
    arrays, th, ph = _point_arrays(
        [[0j, 0j, 0j]], [[0j, 1.0 + 0j, 0j]],
        [[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 0.75,
        [0.4, 0.9, 2.1], [0.2, -0.7, 1.3], np.float64)
    out = np.empty((2, len(th)), dtype=np.complex128)
    for j in range(len(th)):
        tx = np.cos(th[j]) * np.cos(ph[j])
        px = -np.sin(ph[j])
        j_theta = -0.75 * tx  # J = (-w, 0, 0) dotted with theta_hat
        j_phi = -0.75 * px
        out[0, j] = (-1j * k * eta / (4.0 * np.pi)) * j_theta
        out[1, j] = (-1j * k * eta / (4.0 * np.pi)) * j_phi
    scenarios.append(('single-electric-current-element', arrays, params, out))

    # 3. Translation phase factor exp(+i k r_hat . delta_r).
    delta = np.array([0.37, -0.21, 0.53])
    base_arrays, th0, ph0 = _point_arrays(
        [[0j, 0j, 0j]], [[0j, 1.0 + 0j, 0j]],
        [[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]], 0.75,
        [0.4, 0.9, 2.1], [0.2, -0.7, 1.3], np.float64)
    shifted = {key: value.copy() for key, value in base_arrays.items()}
    shifted['position'][0, 0] += delta[0]
    shifted['position'][1, 0] += delta[1]
    shifted['position'][2, 0] += delta[2]
    base_out = _closed_form_from_arrays(base_arrays, params)
    trans_out = np.empty_like(base_out)
    for j in range(len(th0)):
        r_hat = np.array([np.sin(th0[j]) * np.cos(ph0[j]),
                          np.sin(th0[j]) * np.sin(ph0[j]),
                          np.cos(th0[j])])
        trans_out[:, j] = base_out[:, j] * np.exp(1j * k * np.dot(r_hat, delta))
    scenarios.append(('translation-phase-sign', shifted, params, trans_out))

    # 4. Multi-sample vector case including poles theta=0 and theta=pi.
    arrays, th, ph = _point_arrays(
        [[1.0 + 0.5j, -0.3 + 0.2j, 0.0 + 0.0j],
         [-0.2 + 0.1j, 0.0 + 0.0j, -0.5 + 0.3j]],
        [[0.1 - 0.2j, 0.5 + 0.1j, 0.0 + 0.0j],
         [0.7 - 0.1j, 0.0 + 0.0j, 0.4 + 0.2j]],
        [[0.1, 0.05, -0.15], [-0.2, 0.11, 0.23]],
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], 0.4,
        [0.0, np.pi / 2.0, np.pi], [0.6, 0.6, 0.6], np.float64)
    exp4 = _closed_form_from_arrays(arrays, params)
    scenarios.append(('two-sample-pole-directions', arrays, params, exp4))

    # 5. Direction permutation independence with shuffled angles.
    perm = np.array([2, 0, 1])
    perm_arrays = {key: value.copy() for key, value in arrays.items()}
    perm_arrays['theta'] = np.ascontiguousarray(arrays['theta'][perm])
    perm_arrays['phi'] = np.ascontiguousarray(arrays['phi'][perm])
    scenarios.append(('direction-permutation', perm_arrays, params, exp4[:, perm].copy()))

    # 6. Zero fields give exact zero far field.
    zero_arrays = {key: value.copy() for key, value in arrays.items()}
    zero_arrays['e'][:] = 0
    zero_arrays['h'][:] = 0
    scenarios.append(('zero-surface-fields', zero_arrays, params,
                      np.zeros_like(exp4)))

    for dtype in DTYPES:
        target = np.dtype(dtype)
        tag = target.name
        for name, base_arrays, p, base_expected in scenarios:
            cast_arrays = {}
            for key, value in base_arrays.items():
                cast_arrays[key] = np.ascontiguousarray(value, dtype=target)
            expected = np.ascontiguousarray(
                _complex_to_split(base_expected, target), dtype=target)
            yield Case(name + '-' + tag, cast_arrays, dict(p)), expected


def _tol(dtype):
    dt = np.dtype(dtype)
    return 3e-5 if dt == np.dtype('float32') else 2e-12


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
                self.assertEqual(len(case.arrays), 7)
                self.assertIn('k', case.params)
                self.assertIn('eta', case.params)
                self.assertGreater(float(np.min(case.arrays['weight'])), 0.0)
                self.assertTrue(all(np.isfinite(v).all() for v in case.arrays.values()))
                self.assertEqual(case.arrays['e'].shape, (2, 3, shape[0]))
                self.assertEqual(case.arrays['h'].shape, (2, 3, shape[0]))
                self.assertEqual(case.arrays['position'].shape, (3, shape[0]))
                self.assertEqual(case.arrays['normal'].shape, (3, shape[0]))
                self.assertEqual(case.arrays['weight'].shape, (shape[0],))
                self.assertEqual(case.arrays['theta'].shape, (shape[1],))
                self.assertEqual(case.arrays['phi'].shape, (shape[1],))
                for value in case.arrays.values():
                    self.assertEqual(value.dtype, np.dtype(dtype))
                    self.assertTrue(value.flags.c_contiguous)
                norms = np.sqrt((case.arrays['normal'].astype(np.float64) ** 2).sum(axis=0))
                np.testing.assert_allclose(norms, 1.0, rtol=1e-6, atol=1e-6)

    def test_numpy_reference_and_physical(self):
        f = get_operator(OP, 'numpy')
        self.assertIn('numpy_roll', list_implementations(OP, 'numpy'))
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL + [(5, 13), (33, 7)]):
                case = make(shape, dtype, 900 + index, PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(expected.dtype, np.dtype(dtype))
                self.assertEqual(expected.shape, (2, 2, shape[1]))
                actual = f(**case.arrays, **case.params)
                self.assertTrue(actual.flags.c_contiguous)
                _assert_close(self, actual, expected)
        for case, expected in physical_checks():
            out = f(**case.arrays, **case.params)
            _assert_close(self, out, expected)

    def test_numpy_large_cases(self):
        f = get_operator(OP, 'numpy')
        for index, shape in enumerate(CASES):
            for dtype in DTYPES:
                case = make(shape, dtype, 20270101 + index, PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                self.assertEqual(expected.shape, (2, 2, shape[1]))
                _assert_close(self, f(**case.arrays, **case.params), expected)

    def test_identities(self):
        f = get_operator(OP, 'numpy')
        for dtype, tol in (('float32', 3e-5), ('float64', 2e-12)):
            target = np.dtype(dtype)
            case = make((11, 9), dtype, 4321, PARAMS)
            a = case.arrays
            p = case.params
            base = f(**a, **p)
            base_complex = _split_planes_to_complex(base)
            alpha = 0.7 - 0.4j
            rotated = dict(a)
            for key in ('e', 'h'):
                planes = _split_planes_to_complex(a[key])
                rotated[key] = np.ascontiguousarray(
                    _complex_to_split(planes * alpha, target), dtype=target)
            expected = np.ascontiguousarray(
                _complex_to_split(base_complex * alpha, target), dtype=target)
            np.testing.assert_allclose(f(**rotated, **p), expected, rtol=tol, atol=tol)
            # Translation of every sample adds common phase exp(+i k r_hat . delta).
            delta = np.array([0.11, -0.07, 0.05], dtype=np.float64)
            moved = dict(a)
            moved['position'] = np.ascontiguousarray(
                a['position'] + delta[:, None].astype(a['position'].dtype),
                dtype=a['position'].dtype)
            th = a['theta'].astype(np.float64)
            ph = a['phi'].astype(np.float64)
            r_hat = np.stack((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
            phase_shift = np.exp(1j * p['k'] * (r_hat * delta[:, None]).sum(axis=0))
            exp_moved = np.ascontiguousarray(
                _complex_to_split(base_complex * phase_shift[None, :], target),
                dtype=target)
            np.testing.assert_allclose(f(**moved, **p), exp_moved, rtol=tol, atol=tol)

    def test_contract(self):
        f = get_operator(OP, 'numpy')
        case = make((5, 7), 'float32', 77, PARAMS)
        a, p = case.arrays, case.params
        params_bad = [0, -1.0, np.nan, np.inf, -np.inf, True, False,
                      np.bool_(True), '2.0', 1.0 + 0j, None, 1e-99, 1e300]
        for key in ('k', 'eta'):
            for bad in params_bad:
                bad_p = dict(p)
                bad_p[key] = bad
                with self.subTest(param=key, value=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**a, **bad_p)
        for key in ('e', 'h', 'position', 'normal', 'weight', 'theta', 'phi'):
            value = a[key]
            other_dtype = np.float64 if value.dtype == np.float32 else np.float32
            bad_list = [
                value.astype(other_dtype),
                value.astype(np.float16),
                value[..., ::-1],
                value[:0],
                value[None, ...],
                _unaligned_like(value),
            ]
            for bad in bad_list:
                bad_a = dict(a)
                bad_a[key] = bad
                with self.subTest(array=key, shape=bad.shape):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**bad_a, **p)
        # Complex phasors must use split real planes, never complex dtypes.
        for key in ('e', 'h'):
            value = a[key]
            for cdt in (np.complex64, np.complex128):
                bad_a = dict(a)
                bad_a[key] = np.ascontiguousarray(
                    (value[0] + 1j * value[1]).astype(cdt))
                with self.subTest(array=key, dtype=np.dtype(cdt).name):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**bad_a, **p)
            for wrong in (
                np.ascontiguousarray(value[0], dtype=value.dtype),
                np.ascontiguousarray(value[:, :2, :], dtype=value.dtype),
                np.ascontiguousarray(value[:, :, :0], dtype=value.dtype),
            ):
                bad_a = dict(a)
                bad_a[key] = wrong
                with self.subTest(array=key, wrong_shape=wrong.shape):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**bad_a, **p)
        # Wrong trailing dimension for position (M -> M+1) and phi (K -> K+1).
        bad_a = dict(a)
        bad_a['position'] = np.zeros((3, a['position'].shape[1] + 1), dtype=a['position'].dtype)
        with self.assertRaises((TypeError, ValueError)):
            f(**bad_a, **p)
        bad_a = dict(a)
        bad_a['phi'] = np.zeros(a['phi'].shape[0] + 1, dtype=a['phi'].dtype)
        with self.assertRaises((TypeError, ValueError)):
            f(**bad_a, **p)
        # Wrong normal array kind or mixed complex precision on h.
        bad_a = dict(a)
        bad_a['h'] = a['h'].astype(np.complex128)
        with self.assertRaises((TypeError, ValueError)):
            f(**bad_a, **p)
        with self.assertRaises(ValueError):
            f(**a, **p, backend='bogus')
        with self.assertRaises(ValueError):
            f(**a, **p, implementation='bogus')
        with self.assertRaises(ValueError):
            f(**a, **p, implementation='cuda_b256')
        with self.assertRaises((TypeError, ValueError)):
            f(e=list(a['e']), h=a['h'], position=a['position'], normal=a['normal'],
              weight=a['weight'], theta=a['theta'], phi=a['phi'], **p)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_precisions_and_stream(self):
        import cupy as cp
        f_default = get_operator(OP, 'cuda', 'default')
        f_b256 = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in DTYPES:
            for index, shape in enumerate(SMALL + [(19, 23)]):
                case = make(shape, dtype, 5000 + index, PARAMS)
                expected = cpu_reference(case.arrays, case.params)
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    dev = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    before = {k: v.copy() for k, v in dev.items()}
                    out1 = f_default(**dev, **case.params)
                    out2 = f_b256(**dev, **case.params)
                stream.synchronize()
                _assert_close(self, cp.asnumpy(out1), expected)
                _assert_close(self, cp.asnumpy(out2), expected)
                self.assertFalse(any(cp.may_share_memory(out1, v) for v in dev.values()))
                for key in dev:
                    np.testing.assert_array_equal(cp.asnumpy(dev[key]), cp.asnumpy(before[key]))
            for case, expected in physical_checks():
                if case.arrays['e'].dtype != np.dtype(dtype):
                    continue
                dev = {k: cp.asarray(v) for k, v in case.arrays.items()}
                out = f_default(**dev, **case.params)
                _assert_close(self, cp.asnumpy(out), expected)
        host = make((5, 7), 'float32', 88, PARAMS)
        dev = {k: cp.asarray(v) for k, v in host.arrays.items()}
        fc = get_operator(OP, 'cuda')
        with self.assertRaises((TypeError, ValueError)):
            fc(e=host.arrays['e'], h=dev['h'], position=dev['position'],
               normal=dev['normal'], weight=dev['weight'], theta=dev['theta'],
               phi=dev['phi'], **host.params)
        bad = dict(dev)
        bad['theta'] = dev['theta'][::-1]
        with self.assertRaises((TypeError, ValueError)):
            fc(**bad, **host.params)
        with self.assertRaises(ValueError):
            fc(**dev, **host.params, implementation='numpy_roll')


if __name__ == '__main__':
    unittest.main()
