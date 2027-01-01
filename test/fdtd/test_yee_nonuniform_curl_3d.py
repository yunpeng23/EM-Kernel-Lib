"""Independent double-precision oracle, analytic checks, uniform degeneration,
step sensitivity and true-entry tests for fdtd.yee_nonuniform_curl_3d."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.yee_nonuniform_curl_3d'


def _axis_steps(n, phase, dtype):
    m = np.arange(n, dtype=np.float64)
    return (1.0 + 0.25 * np.sin(2.0 * np.pi * m / n + phase)).astype(dtype)


def _arrays(shape, dtype, seed, uniform=None):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    nx, ny, nz = shape
    if uniform is not None:
        dx, dy, dz = uniform
        hx = np.full(nx, dx, dtype=dtype)
        hy = np.full(ny, dy, dtype=dtype)
        hz = np.full(nz, dz, dtype=dtype)
    else:
        hx = _axis_steps(nx, 0.3, dtype)
        hy = _axis_steps(ny, 1.1, dtype)
        hz = _axis_steps(nz, 2.2, dtype)
    return {
        'field': rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype),
        'hx': hx,
        'hy': hy,
        'hz': hz,
    }


def cpu_reference(arrays, params=None):
    """Independent float64 vectorised oracle using explicit base-index steps."""
    dtype = np.dtype(arrays['field'].dtype)
    f = np.asarray(arrays['field'], dtype=np.float64)
    hx = np.asarray(arrays['hx'], dtype=np.float64)
    hy = np.asarray(arrays['hy'], dtype=np.float64)
    hz = np.asarray(arrays['hz'], dtype=np.float64)
    nx, ny, nz = f.shape[1:]
    fx, fy, fz = f[0], f[1], f[2]
    zero = np.zeros((nx, ny, nz), dtype=np.float64)
    if nx > 1:
        ip = (np.arange(nx) + 1) % nx
        dx_fy = (fy[ip, :, :] - fy) / hx[:, None, None]
        dx_fz = (fz[ip, :, :] - fz) / hx[:, None, None]
    else:
        dx_fy = dx_fz = zero
    if ny > 1:
        jp = (np.arange(ny) + 1) % ny
        dy_fz = (fz[:, jp, :] - fz) / hy[None, :, None]
        dy_fx = (fx[:, jp, :] - fx) / hy[None, :, None]
    else:
        dy_fz = dy_fx = zero
    if nz > 1:
        kp = (np.arange(nz) + 1) % nz
        dz_fx = (fx[:, :, kp] - fx) / hz[None, None, :]
        dz_fy = (fy[:, :, kp] - fy) / hz[None, None, :]
    else:
        dz_fx = dz_fy = zero
    out = np.empty_like(f)
    out[0] = dy_fz - dz_fy
    out[1] = dz_fx - dx_fz
    out[2] = dx_fy - dy_fx
    return out.astype(dtype)


def _scalar_reference(arrays, params=None):
    """Literal per-point loop in float64, used only on small grids."""
    dtype = np.dtype(arrays['field'].dtype)
    f = np.asarray(arrays['field'], dtype=np.float64)
    hx = np.asarray(arrays['hx'], dtype=np.float64)
    hy = np.asarray(arrays['hy'], dtype=np.float64)
    hz = np.asarray(arrays['hz'], dtype=np.float64)
    nx, ny, nz = f.shape[1:]
    out = np.empty_like(f)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                ip = (i + 1) % nx
                jp = (j + 1) % ny
                kp = (k + 1) % nz
                dy_fz = (0.0 if ny == 1 else
                         (f[2, i, jp, k] - f[2, i, j, k]) / hy[j])
                dz_fy = (0.0 if nz == 1 else
                         (f[1, i, j, kp] - f[1, i, j, k]) / hz[k])
                out[0, i, j, k] = dy_fz - dz_fy
                dz_fx = (0.0 if nz == 1 else
                         (f[0, i, j, kp] - f[0, i, j, k]) / hz[k])
                dx_fz = (0.0 if nx == 1 else
                         (f[2, ip, j, k] - f[2, i, j, k]) / hx[i])
                out[1, i, j, k] = dz_fx - dx_fz
                dx_fy = (0.0 if nx == 1 else
                         (f[1, ip, j, k] - f[1, i, j, k]) / hx[i])
                dy_fx = (0.0 if ny == 1 else
                         (f[0, i, jp, k] - f[0, i, j, k]) / hy[j])
                out[2, i, j, k] = dx_fy - dy_fx
    return out.astype(dtype)


def physical_checks():
    """Hand example, constant-field zero curl and single-pulse responses."""
    for dtype in (np.float32, np.float64):
        dtp = np.dtype(dtype)
        tag = dtp.name

        # Contract hand example: nx=2, ny=nz=1, hx=(1,3), Fy=(2,5).
        field = np.zeros((3, 2, 1, 1), dtype=dtp)
        field[1, 0, 0, 0] = 2.0
        field[1, 1, 0, 0] = 5.0
        hx = np.array([1.0, 3.0], dtype=dtp)
        ones_y = np.ones(1, dtype=dtp)
        expected = np.zeros((3, 2, 1, 1), dtype=dtp)
        expected[2, 0, 0, 0] = 3.0
        expected[2, 1, 0, 0] = -1.0
        yield (Case('curl-hand-' + tag,
                    {'field': field, 'hx': hx, 'hy': ones_y,
                     'hz': ones_y.copy()}, {}), expected)

        # Same hand example with uniform hx=(1,1) gives (3,-3), matching the
        # existing uniform forward curl.
        uniform = np.ones(2, dtype=dtp)
        expected_u = expected.copy()
        expected_u[2, 1, 0, 0] = -3.0
        yield (Case('curl-hand-uniform-' + tag,
                    {'field': field.copy(), 'hx': uniform,
                     'hy': ones_y.copy(), 'hz': ones_y.copy()}, {}),
               expected_u)

        # Constant vector field has zero curl even with nonuniform steps.
        shape = (2, 3, 4)
        const = np.array([1.25, -0.75, 2.0], dtype=np.float64).reshape(
            3, 1, 1, 1)
        field_const = np.broadcast_to(const, (3, *shape)).astype(dtp).copy()
        yield (Case('curl-constant-' + tag,
                    {'field': field_const,
                     'hx': _axis_steps(shape[0], 0.3, dtp),
                     'hy': _axis_steps(shape[1], 1.1, dtp),
                     'hz': _axis_steps(shape[2], 2.2, dtp)}, {}),
               np.zeros((3, *shape), dtype=dtp))

        # Unit pulses in each component; the four affected values follow
        # directly from the base-index forward difference with periodic wrap.
        shape = (2, 3, 4)
        hx = np.array([0.8, 1.3], dtype=dtp)
        hy = np.array([0.7, 1.1, 1.5], dtype=dtp)
        hz = np.array([0.9, 1.2, 1.4, 1.7], dtype=dtp)
        hxf = hx.astype(np.float64)
        hyf = hy.astype(np.float64)
        hzf = hz.astype(np.float64)
        for component in range(3):
            field = np.zeros((3, *shape), dtype=dtp)
            field[component, 0, 0, 0] = 1.0
            expected = np.zeros((3, *shape), dtype=np.float64)
            if component == 0:
                expected[1, 0, 0, 0] = -1.0 / hzf[0]
                expected[1, 0, 0, -1] = 1.0 / hzf[-1]
                expected[2, 0, 0, 0] = 1.0 / hyf[0]
                expected[2, 0, -1, 0] = -1.0 / hyf[-1]
            elif component == 1:
                expected[2, 0, 0, 0] = -1.0 / hxf[0]
                expected[2, -1, 0, 0] = 1.0 / hxf[-1]
                expected[0, 0, 0, 0] = 1.0 / hzf[0]
                expected[0, 0, 0, -1] = -1.0 / hzf[-1]
            else:
                expected[0, 0, 0, 0] = -1.0 / hyf[0]
                expected[0, 0, -1, 0] = 1.0 / hyf[-1]
                expected[1, 0, 0, 0] = 1.0 / hxf[0]
                expected[1, -1, 0, 0] = -1.0 / hxf[-1]
            yield (Case('curl-pulse-' + str(component) + '-' + tag,
                        {'field': field, 'hx': hx.copy(), 'hy': hy.copy(),
                         'hz': hz.copy()}, {}), expected.astype(dtp))


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    tol = 3e-5 if actual.dtype == np.float32 else 2e-12
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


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

    def test_numpy_registered_candidates(self):
        self.run_backend('numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_registered_candidates(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            self.run_backend('cuda')

    def test_physical_checks(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for case, expected in physical_checks():
            with self.subTest(case=case.name):
                out = f(**case.arrays)
                _assert_close(self, out, expected)

    def test_shapes_and_oracle(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shapes = [(1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1),
                  (2, 3, 4), (4, 3, 2), (17, 19, 23)]
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(shapes):
                with self.subTest(shape=shape, dtype=np.dtype(dtype).name):
                    arrays = _arrays(shape, dtype, 700 + index)
                    before = {k: v.tobytes() for k, v in arrays.items()}
                    out = f(**arrays)
                    self.assertTrue(np.isfinite(out).all())
                    _assert_close(self, out, cpu_reference(arrays))
                    self.assertTrue(out.flags.c_contiguous)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_scalar_loop_reference(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 3, 4), dtype, 760)
            with self.subTest(dtype=np.dtype(dtype).name):
                out = f(**arrays)
                expected = _scalar_reference(arrays)
                _assert_close(self, out, expected)
                _assert_close(self, cpu_reference(arrays), expected)

    def test_uniform_degeneration(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        existing = get_operator('fdtd.yee_curl_forward_3d', 'numpy')
        spacing = (0.7, 1.1, 0.9)
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3),
                                           (2, 3, 4), (5, 7, 9))):
                arrays = _arrays(shape, dtype, 2600 + index,
                                 uniform=spacing)
                ours = f(**arrays)
                theirs = existing(field=arrays['field'], spacing=spacing)
                with self.subTest(dtype=np.dtype(dtype).name, shape=shape):
                    np.testing.assert_allclose(
                        ours.astype(np.float64),
                        theirs.astype(np.float64), rtol=tol, atol=tol)

    def test_line_and_reflection_symmetry(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (2, 3, 4)
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            arrays = _arrays(shape, dtype, 2200)
            base = f(**arrays)
            alpha = 0.75
            scaled = dict(arrays)
            scaled['field'] = (alpha * arrays['field']).astype(dtype)
            with self.subTest(dtype=np.dtype(dtype).name, check='scale'):
                np.testing.assert_allclose(
                    f(**scaled).astype(np.float64),
                    alpha * base.astype(np.float64), rtol=tol, atol=tol)

            # Reflection y<->z has determinant -1: swapping y,z axes and
            # components must negate the axial-vector curl.
            other = _arrays(shape, dtype, 2201)
            summed = dict(arrays)
            summed['field'] = (arrays['field'] + other['field']).astype(dtype)
            with self.subTest(dtype=np.dtype(dtype).name, check='linearity'):
                np.testing.assert_allclose(
                    f(**summed).astype(np.float64),
                    (base.astype(np.float64)
                     + f(**other).astype(np.float64)), rtol=tol, atol=tol)

            field_swap = np.ascontiguousarray(
                arrays['field'].transpose(0, 1, 3, 2)[[0, 2, 1]])
            swapped = {
                'field': field_swap,
                'hx': arrays['hx'],
                'hy': arrays['hz'],
                'hz': arrays['hy'],
            }
            expected_swap = -np.transpose(base[[0, 2, 1]], (0, 1, 3, 2))
            with self.subTest(dtype=np.dtype(dtype).name, check='reflection'):
                np.testing.assert_allclose(
                    f(**swapped).astype(np.float64),
                    expected_swap.astype(np.float64), rtol=tol, atol=tol)

    def test_step_sensitivity(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (2, 3, 4)
        for dtype in (np.float32, np.float64):
            arrays = _arrays(shape, dtype, 2250)
            base = f(**arrays)
            for key, unaffected in (('hx', 0), ('hy', 1), ('hz', 2)):
                modified = {k: v.copy() for k, v in arrays.items()}
                modified[key][0] *= 1.5
                out = f(**modified)
                with self.subTest(dtype=np.dtype(dtype).name, key=key):
                    _assert_close(self, out, cpu_reference(modified))
                    np.testing.assert_array_equal(out[unaffected],
                                                  base[unaffected])
                    self.assertFalse(np.allclose(
                        out[(unaffected + 1) % 3], base[(unaffected + 1) % 3],
                        rtol=3e-5, atol=3e-5))

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        arrays = _arrays((2, 3, 4), np.float32, 2350)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**arrays)
        _assert_close(self, out, cpu_reference(arrays))

    def test_direct_numpy_entry(self):
        from emkernels.ops.fdtd.yee_nonuniform_curl_3d import (
            yee_nonuniform_curl_3d as call)
        arrays = _arrays((2, 3, 4), np.float64, 2360)
        out = call(**arrays)
        _assert_close(self, out, cpu_reference(arrays))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float32, np.float64):
            arrays = _arrays((2, 3, 4), dtype, 2400)
            _assert_close(self, f(**arrays), cpu_reference(arrays))
            other = np.float64 if dtype == np.float32 else np.float32

            value = arrays['field']
            bad_fields = [
                value.astype(np.int32),
                value.astype(other),
                value.astype(np.float16),
                value.astype(np.complex64),
                value[..., ::-1],
                value[..., :0],
                value[:2],
                value[:1],
                value[None, ...],
                value.reshape(3, -1),
                value[..., :-1],
                _unaligned_like(value),
                np.array(1.0, dtype=dtype),
            ]
            for bad in bad_fields:
                with self.subTest(dtype=np.dtype(dtype).name,
                                  field_shape=np.shape(bad)):
                    with self.assertRaises((TypeError, ValueError)):
                        f(field=bad, hx=arrays['hx'], hy=arrays['hy'],
                          hz=arrays['hz'])

            for key in ('hx', 'hy', 'hz'):
                step = arrays[key]
                bad_steps = [
                    step.astype(np.int32),
                    step.astype(other),
                    step.astype(np.float16),
                    np.concatenate((step, step[:1])),
                    step[:-1],
                    step[:0],
                    step[None, :],
                    step[::-1],
                    _unaligned_like(step),
                    np.array(1.0, dtype=dtype),
                ]
                for bad in bad_steps:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=np.dtype(dtype).name, key=key,
                                      step_shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified)

        arrays = _arrays((2, 3, 4), np.float32, 2401)
        for bad in (1.0, [1.0, 2.0], None):
            with self.subTest(field=bad):
                with self.assertRaises((TypeError, ValueError)):
                    f(field=bad, hx=arrays['hx'], hy=arrays['hy'],
                      hz=arrays['hz'], backend='numpy')
        with self.assertRaises(ValueError):
            f(**arrays, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**arrays, implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_entry_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3),
                                           (5, 3, 4), (17, 19, 23))):
                host = _arrays(shape, dtype, 3000 + index)
                before = {k: v.copy() for k, v in host.items()}
                expected = cpu_reference(host)
                stream = cp.cuda.Stream(non_blocking=True)
                explicit = None
                with stream:
                    device = {k: cp.asarray(v) for k, v in host.items()}
                    out = f(**device)
                    if index == 0:
                        explicit = f_explicit(**device)
                    with self.assertRaises(TypeError):
                        f(**host)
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

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_direct_entry(self):
        import cupy as cp
        from emkernels.ops.fdtd.yee_nonuniform_curl_3d import (
            yee_nonuniform_curl_3d as call)
        host = _arrays((2, 3, 4), np.float64, 3200)
        device = {k: cp.asarray(v) for k, v in host.items()}
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            out = call(**device)
        stream.synchronize()
        _assert_close(self, cp.asnumpy(out), cpu_reference(host))


class RealShapes(unittest.TestCase):
    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_large_double(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.workloads import make_case
        f = get_operator(OP, 'cuda')
        for i, m in enumerate((32, 64, 128)):
            case = make_case(OP, (m,) * 3, 'float64', 20261230 + i)
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            np.testing.assert_allclose(
                got, cpu_reference(case.arrays, case.params),
                rtol=2e-12, atol=2e-12)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_large_single(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.workloads import make_case
        f = get_operator(OP, 'cuda')
        for i, m in enumerate((32, 64, 128)):
            case = make_case(OP, (m,) * 3, 'float32', 20262230 + i)
            device = {k: cp.asarray(v) for k, v in case.arrays.items()}
            got = cp.asnumpy(f(**device, **case.params))
            np.testing.assert_allclose(
                got, cpu_reference(case.arrays, case.params),
                rtol=3e-5, atol=3e-5)
