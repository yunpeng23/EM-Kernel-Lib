"""Independent double-precision oracle and checks for material interpolation."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.yee_material_interpolation_3d'
SHAPE = (3, 4, 5)


def _arrays(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    return {'material': rng.uniform(-2.0, 3.0, shape).astype(dtype)}


def cpu_reference(arrays, params):
    """Independent float64 explicit-slice periodic reference, cast back."""
    dtype = arrays['material'].dtype
    m = np.asarray(arrays['material'], dtype=np.float64)

    def prev(v, axis):
        n = v.shape[axis]
        out = np.empty_like(v)
        if n == 1:
            out[...] = v
            return out
        src = [slice(None)] * v.ndim
        dst = [slice(None)] * v.ndim
        src[axis] = slice(0, n - 1)
        dst[axis] = slice(1, n)
        out[tuple(dst)] = v[tuple(src)]
        src[axis] = n - 1
        dst[axis] = 0
        out[tuple(dst)] = v[tuple(src)]
        return out

    mx = prev(m, 0)
    my = prev(m, 1)
    mz = prev(m, 2)
    ox = (m + my + mz + prev(my, 2)) * 0.25
    oy = (m + mx + mz + prev(mx, 2)) * 0.25
    oz = (m + mx + my + prev(mx, 1)) * 0.25
    return np.stack((ox, oy, oz), axis=0).astype(dtype)


def _pulse_expected(shape, pos, dtype):
    """Explicit 1/4 weights at wrapped receiver cells for a unit pulse."""
    nx, ny, nz = shape
    i, j, k = pos
    out = np.zeros((3, *shape), dtype=np.float64)
    for jj in (j, (j + 1) % ny):
        for kk in (k, (k + 1) % nz):
            out[0, i, jj, kk] += 0.25
    for ii in (i, (i + 1) % nx):
        for kk in (k, (k + 1) % nz):
            out[1, ii, j, kk] += 0.25
    for ii in (i, (i + 1) % nx):
        for jj in (j, (j + 1) % ny):
            out[2, ii, jj, k] += 0.25
    return out.astype(dtype)


def physical_checks():
    """Analytic constants and the contract's origin/end unit-pulse cases."""
    for dtype in (np.float32, np.float64):
        tag = np.dtype(dtype).name
        for index, value in enumerate((0.0, 2.5, -3.25)):
            arrays = {'material': np.full(SHAPE, value, dtype=dtype)}
            expected = np.full((3, *SHAPE), value, dtype=dtype)
            yield Case(f'interp-constant-{tag}-{index}', arrays, {}), expected

        for label, shape, pos in (
            ('origin', (2, 3, 4), (0, 0, 0)),
            ('wrap', (2, 3, 4), (1, 2, 3)),
        ):
            material = np.zeros(shape, dtype=dtype)
            material[pos] = 1.0
            yield (Case(f'interp-pulse-{label}-{tag}',
                        {'material': material}, {}),
                   _pulse_expected(shape, pos, dtype))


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
                    _assert_close(self, out, cpu_reference(arrays, {}))
                    self.assertTrue(out.flags.c_contiguous)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_constant_and_linearity(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            for shape in (SHAPE, (1, 1, 1), (1, 2, 3)):
                for value in (0.0, -2.5, 3.25):
                    material = np.full(shape, value, dtype=dtype)
                    expected = np.full((3, *shape), value, dtype=dtype)
                    with self.subTest(dtype=np.dtype(dtype).name, shape=shape,
                                      value=value):
                        _assert_close(self, f(material=material), expected)

            shape = (4, 5, 6)
            a = _arrays(shape, dtype, 2100)['material']
            b = _arrays(shape, dtype, 2101)['material']
            fa = f(material=a)
            fb = f(material=b)
            alpha, beta = 0.75, -1.25
            left = f(material=(alpha * a + beta * b).astype(dtype))
            right = (alpha * fa.astype(np.float64) +
                     beta * fb.astype(np.float64))
            with self.subTest(dtype=np.dtype(dtype).name, check='linearity'):
                np.testing.assert_allclose(left.astype(np.float64), right,
                                           rtol=tol, atol=tol)

    def test_unit_pulse_and_degenerate(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shapes = ((2, 3, 4), (1, 1, 1), (1, 2, 3), (3, 1, 5),
                  (5, 7, 1), (2, 2, 2))
        for dtype in (np.float32, np.float64):
            for shape in shapes:
                candidates = ((0, 0, 0), tuple(n - 1 for n in shape))
                for pos in dict.fromkeys(candidates):
                    material = np.zeros(shape, dtype=dtype)
                    material[pos] = 1.0
                    expected = _pulse_expected(shape, pos, dtype)
                    with self.subTest(dtype=np.dtype(dtype).name,
                                      shape=shape, pos=pos):
                        _assert_close(self, f(material=material), expected)

    def test_fourier_modes(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (4, 5, 6)
        nx, ny, nz = shape
        ii, jj, kk = np.indices(shape, dtype=np.float64)
        modes = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                 (1, 2, 3), (2, 4, 5))
        for dtype in (np.float32, np.float64):
            for mx, my, mz in modes:
                tx = 2.0 * np.pi * mx / nx
                ty = 2.0 * np.pi * my / ny
                tz = 2.0 * np.pi * mz / nz
                phase = tx * ii + ty * jj + tz * kk
                base = np.exp(1j * phase)
                gx = ((1.0 + np.exp(-1j * ty)) * 0.5 *
                      (1.0 + np.exp(-1j * tz)) * 0.5)
                gy = ((1.0 + np.exp(-1j * tx)) * 0.5 *
                      (1.0 + np.exp(-1j * tz)) * 0.5)
                gz = ((1.0 + np.exp(-1j * tx)) * 0.5 *
                      (1.0 + np.exp(-1j * ty)) * 0.5)
                gain = np.array([gx, gy, gz])[:, None, None, None]
                weighted = gain * base[None, :, :, :]
                for label, values, take in (
                    ('cos', np.cos(phase), np.real),
                    ('sin', np.sin(phase), np.imag),
                ):
                    material = values.astype(dtype)
                    expected = take(weighted).astype(dtype)
                    with self.subTest(dtype=np.dtype(dtype).name,
                                      mode=(mx, my, mz), kind=label):
                        _assert_close(self, f(material=material), expected)

    def test_conservation(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shape = (4, 5, 6)
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype == np.float32 else 2e-12
            rng = np.random.default_rng(2500)
            material = rng.uniform(1.0, 4.0, shape).astype(dtype)
            out = f(material=material)
            total = float(material.astype(np.float64).sum())
            for channel in range(3):
                got = float(out[channel].astype(np.float64).sum())
                with self.subTest(dtype=np.dtype(dtype).name,
                                  channel=channel):
                    np.testing.assert_allclose(got, total, rtol=tol, atol=tol)
                    np.testing.assert_allclose(got / material.size,
                                               total / material.size,
                                               rtol=tol, atol=tol)

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        arrays = _arrays(SHAPE, np.float32, 2350)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**arrays)
        _assert_close(self, out, cpu_reference(arrays, {}))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in (np.float32, np.float64):
            material = _arrays((2, 3, 4), dtype, 2400)['material']
            bad_arrays = [
                material.astype(np.int32),
                material.astype(np.float16),
                material.astype(np.complex64),
                material[..., ::-1],
                material[..., :0],
                material[:0],
                material[None, ...],
                material.reshape(material.shape[0], -1),
                np.zeros((3, *material.shape), dtype=dtype),
                _unaligned_like(material),
                np.array(1.0, dtype=dtype),
            ]
            for index, bad in enumerate(bad_arrays):
                with self.subTest(dtype=np.dtype(dtype).name, bad=index,
                                  shape=np.shape(bad)):
                    with self.assertRaises((TypeError, ValueError)):
                        f(material=bad)

        material = _arrays((2, 3, 4), np.float32, 2401)['material']
        for bad in (1.0, [1.0, 2.0], None):
            with self.assertRaises((TypeError, ValueError)):
                f(material=bad, backend='numpy')
        with self.assertRaises(ValueError):
            f(material=material, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(material=material, implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in (np.float32, np.float64):
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3), (5, 3, 4),
                                           (17, 19, 23))):
                host = _arrays(shape, dtype, 3000 + index)
                before = {k: v.copy() for k, v in host.items()}
                expected = cpu_reference(host, {})
                stream = cp.cuda.Stream(non_blocking=True)
                explicit = None
                with stream:
                    device = {k: cp.asarray(v) for k, v in host.items()}
                    out = f(**device)
                    if index == 0:
                        explicit = f_explicit(**device)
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


class PublicEntry(unittest.TestCase):
    def test_public_binding(self):
        from emkernels import fdtd
        from emkernels.registry import registration
        self.assertIs(getattr(fdtd, OP.split('.')[1]), registration(OP).call)
