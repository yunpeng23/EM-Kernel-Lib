"""Independent double-precision reference and physical limit checks."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case
from emkernels.test.material.case_anisotropic_material_update import CASES, DTYPES, PARAMS, SMALL, make

OP = 'material.anisotropic_material_update'
SEEDS = (20270110, 20270111, 20270112)
EPS0 = 8.8541878128e-12


def cpu_reference(arrays, params):
    """Independent vectorized float64 reference, cast to input dtype."""
    e = np.asarray(arrays['e'], dtype=np.float64)
    eps = np.asarray(arrays['eps_tensor'], dtype=np.float64)
    eps0 = float(params['eps0'])
    ex, ey, ez = e[0], e[1], e[2]
    xx, yy, zz, xy, xz, yz = eps
    out = np.stack((
        eps0 * (xx * ex + xy * ey + xz * ez),
        eps0 * (xy * ex + yy * ey + yz * ez),
        eps0 * (xz * ex + yz * ey + zz * ez),
    ), axis=0)
    return np.ascontiguousarray(out, dtype=arrays['e'].dtype)


def physical_checks():
    """Yield analytic/limit Case, expected pairs with matching shape and dtype."""
    eps0 = EPS0
    e = np.array([1.0, -2.0, 0.5], dtype=np.float64).reshape(3, 1, 1, 1)
    tensor = np.array([2.0, 3.0, 4.0, 0.5, 0.0, 0.0],
                      dtype=np.float64).reshape(6, 1, 1, 1)
    expected = (eps0 * np.array([1.0, -5.5, 2.0],
                                dtype=np.float64)).reshape(3, 1, 1, 1)
    yield (Case('anisotropic-hand',
                {'e': e, 'eps_tensor': tensor}, {'eps0': eps0}),
           expected)

    shape = (2, 3, 4)
    rng = np.random.default_rng(101)
    e = rng.uniform(-1.0, 1.0, (3, *shape))
    diag = rng.uniform(1.5, 4.0, (3, *shape))
    tensor = np.zeros((6, *shape), dtype=np.float64)
    tensor[:3] = diag
    expected = np.stack([eps0 * diag[c] * e[c] for c in range(3)], axis=0)
    yield (Case('anisotropic-diagonal',
                {'e': e, 'eps_tensor': tensor}, {'eps0': eps0}),
           expected)

    shape = (2, 2, 3)
    rng = np.random.default_rng(102)
    e = rng.uniform(-1.0, 1.0, (3, *shape))
    tensor = np.zeros((6, *shape), dtype=np.float64)
    tensor[:3] = 1.0
    yield (Case('anisotropic-identity',
                {'e': e, 'eps_tensor': tensor}, {'eps0': eps0}),
           eps0 * e)

    shape = (2, 3, 2)
    e = np.zeros((3, *shape), dtype=np.float64)
    tensor = np.zeros((6, *shape), dtype=np.float64)
    tensor[:3] = 2.0
    yield (Case('anisotropic-zero-field',
                {'e': e, 'eps_tensor': tensor}, {'eps0': eps0}),
           np.zeros((3, *shape), dtype=np.float64))

    axis = np.array([1.0, 2.0, 3.0])
    axis = axis / np.linalg.norm(axis)
    angle = 0.37
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    rot = (np.eye(3) + np.sin(angle) * skew +
           (1.0 - np.cos(angle)) * (skew @ skew))
    shape = (1, 2, 2)
    rng = np.random.default_rng(103)
    e = rng.uniform(-1.0, 1.0, (3, *shape))
    diag = rng.uniform(1.5, 4.0, (3, *shape))
    d_diag = eps0 * diag * e
    e_rot = np.einsum('ij,j...->i...', rot, e)
    d_rot = np.einsum('ij,j...->i...', rot, d_diag)
    matrix = np.einsum('ia,ja,a...->ij...', rot, rot, diag)
    tensor = np.stack((matrix[0, 0], matrix[1, 1], matrix[2, 2],
                       matrix[0, 1], matrix[0, 2], matrix[1, 2]), axis=0)
    yield (Case('anisotropic-rotation',
                {'e': np.ascontiguousarray(e_rot),
                 'eps_tensor': np.ascontiguousarray(tensor)},
                {'eps0': eps0}),
           d_rot)


def _assert_close(test, actual, expected):
    test.assertEqual(actual.shape, expected.shape)
    test.assertEqual(actual.dtype, expected.dtype)
    test.assertTrue(np.isfinite(actual).all())
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    scale = float(np.max(np.abs(e))) if e.size else 0.0
    err = float(np.max(np.abs(a - e))) if e.size else 0.0
    if actual.dtype == np.float32:
        rtol, floor = 3e-5, 1e-36
    else:
        rtol, floor = 2e-12, 1e-30
    test.assertLessEqual(
        err, rtol * scale + floor,
        'max_abs_error=%r exceeds rtol=%r*scale=%r + floor=%r' % (
            err, rtol, scale, floor))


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
        shapes = list(dict.fromkeys(
            list(SMALL) + [(1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1),
                           (2, 3, 4), (4, 3, 2), (17, 19, 23)]))
        for dtype in DTYPES:
            for index, shape in enumerate(shapes):
                with self.subTest(shape=shape, dtype=dtype):
                    case = make(shape, dtype, 700 + index, PARAMS)
                    arrays, params = case.arrays, case.params
                    before = {k: v.tobytes() for k, v in arrays.items()}
                    out = f(**arrays, **params)
                    _assert_close(self, out, cpu_reference(arrays, params))
                    self.assertTrue(out.flags.c_contiguous)
                    self.assertEqual(out.dtype, arrays['e'].dtype)
                    self.assertEqual(out.shape, arrays['e'].shape)
                    for key, value in arrays.items():
                        self.assertEqual(value.tobytes(), before[key],
                                         'input was modified: ' + key)
                        self.assertFalse(np.shares_memory(out, value))

    def test_explicit_numpy_implementation(self):
        from emkernels.registry import get_operator
        case = make((2, 3, 4), 'float32', 2350, PARAMS)
        f = get_operator(OP, 'numpy', 'numpy_roll')
        out = f(**case.arrays, **case.params)
        _assert_close(self, out, cpu_reference(case.arrays, case.params))

    def test_identities(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            case = make((2, 3, 4), dtype, 2300, PARAMS)
            arrays, params = case.arrays, case.params
            base = f(**arrays, **params)
            alpha = 1.5
            scaled_e = (arrays['e'].astype(np.float64) * alpha).astype(dt)
            out_e = f(e=scaled_e, eps_tensor=arrays['eps_tensor'], **params)
            expected = (base.astype(np.float64) * alpha).astype(dt)
            _assert_close(self, out_e, expected)
            scaled_t = (arrays['eps_tensor'].astype(np.float64) * alpha).astype(dt)
            out_t = f(e=arrays['e'], eps_tensor=scaled_t, **params)
            _assert_close(self, out_t, expected)

            shape = (2, 3, 4)
            zero = np.zeros((3, *shape), dtype=dt)
            out = f(e=zero, eps_tensor=arrays['eps_tensor'], **params)
            self.assertTrue(np.all(out == 0))
            ident = np.zeros((6, *shape), dtype=dt)
            ident[:3] = 1.0
            out = f(e=arrays['e'], eps_tensor=ident, **params)
            e64 = arrays['e'].astype(np.float64)
            expected = (float(params['eps0']) * e64).astype(dt)
            _assert_close(self, out, expected)
            diag = np.zeros((6, *shape), dtype=dt)
            diag[:3] = arrays['eps_tensor'][:3]
            out = f(e=arrays['e'], eps_tensor=diag, **params)
            expected = (float(params['eps0']) *
                        arrays['eps_tensor'][:3].astype(np.float64) *
                        e64).astype(dt)
            _assert_close(self, out, expected)

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            dt = np.dtype(dtype)
            case = make((2, 3, 4), dtype, 2400, PARAMS)
            arrays, params = case.arrays, case.params
            for eps0 in (params['eps0'], 1.0, np.float64(params['eps0'])):
                out = f(**arrays, eps0=eps0)
                _assert_close(self, out,
                              cpu_reference(arrays, {'eps0': float(eps0)}))
            bad_scalars = (0, -0.1, np.nan, np.inf, -np.inf, True, False,
                           np.bool_(True), '1e-12', 1 + 2j, None)
            if dt == np.float32:
                bad_scalars = bad_scalars + (1e-99, 1e300, -1e300)
            for bad in bad_scalars:
                with self.subTest(dtype=dtype, eps0=bad):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**arrays, eps0=bad)
            for bad in (1.0, [1.0, 2.0], None):
                with self.assertRaises((TypeError, ValueError)):
                    f(e=bad, eps_tensor=arrays['eps_tensor'], eps0=EPS0,
                      backend='numpy')
            other = np.float64 if dt == np.float32 else np.float32
            for key in ('e', 'eps_tensor'):
                value = arrays[key]
                bad_arrays = [
                    value.astype(np.int32),
                    value.astype(other),
                    value.astype(np.float16),
                    value[..., ::-1],
                    value[..., :0],
                    value[..., :-1],
                    value[None, ...],
                    value.reshape(value.shape[0], -1),
                    _unaligned_like(value),
                    value[:1],
                ]
                for bad in bad_arrays:
                    modified = dict(arrays)
                    modified[key] = bad
                    with self.subTest(dtype=dtype, key=key,
                                      shape=np.shape(bad)):
                        with self.assertRaises((TypeError, ValueError)):
                            f(**modified, eps0=EPS0)
        case = make((2, 3, 4), np.float32, 2401, PARAMS)
        with self.assertRaises(ValueError):
            f(**case.arrays, **case.params, backend='not-a-backend')
        with self.assertRaises(ValueError):
            f(**case.arrays, **case.params,
              implementation='not-an-implementation')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'not-an-implementation')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_oracle_and_stream(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        f_explicit = get_operator(OP, 'cuda', 'cuda_b256')
        for dtype in DTYPES:
            for index, shape in enumerate(((1, 1, 1), (1, 2, 3), (5, 3, 4),
                                           (17, 19, 23))):
                host_case = make(shape, dtype, 3000 + index, PARAMS)
                host, params = host_case.arrays, host_case.params
                before = {k: v.copy() for k, v in host.items()}
                expected = cpu_reference(host, params)
                stream = cp.cuda.Stream(non_blocking=True)
                explicit = None
                with stream:
                    device = {k: cp.asarray(v) for k, v in host.items()}
                    out = f(**device, **params)
                    if index == 0:
                        explicit = f_explicit(**device, **params)
                stream.synchronize()
                actual = cp.asnumpy(out)
                with self.subTest(shape=shape, dtype=dtype):
                    _assert_close(self, actual, expected)
                    for key, value in device.items():
                        np.testing.assert_array_equal(cp.asnumpy(value),
                                                      before[key])
                        self.assertFalse(cp.may_share_memory(out, value))
                    if explicit is not None:
                        _assert_close(self, cp.asnumpy(explicit), expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_rejects_host_arrays(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        case = make((1, 2, 3), 'float32', 3050, PARAMS)
        with self.assertRaises((TypeError, ValueError)):
            f(**case.arrays, **case.params)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        case = make((3, 3, 3), 'float32', 3060, PARAMS)
        host, params = case.arrays, case.params
        device = {k: cp.asarray(v) for k, v in host.items()}
        for key in host:
            bad_arrays = (
                cp.asarray(host[key].astype(np.int32)),
                cp.asfortranarray(cp.asarray(host[key])),
                cp.asarray(host[key][..., :0]),
            )
            for bad in bad_arrays:
                modified = dict(device)
                modified[key] = bad
                with self.subTest(key=key, shape=bad.shape, dtype=bad.dtype):
                    with self.assertRaises((TypeError, ValueError)):
                        f(**modified, **params)


class RealShapes(unittest.TestCase):
    def test_cpu_real_shapes(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        for dtype in DTYPES:
            for shape, seed in zip(CASES, SEEDS):
                with self.subTest(shape=shape, dtype=dtype):
                    case = make(shape, dtype, seed, PARAMS)
                    before = {k: v.tobytes() for k, v in case.arrays.items()}
                    out = f(**case.arrays, **case.params)
                    _assert_close(self, out, cpu_reference(case.arrays, case.params))
                    for key, value in case.arrays.items():
                        self.assertEqual(value.tobytes(), before[key])

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_real_shapes(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        for dtype in DTYPES:
            for shape, seed in zip(CASES, SEEDS):
                with self.subTest(shape=shape, dtype=dtype):
                    case = make(shape, dtype, seed, PARAMS)
                    device = {k: cp.asarray(v) for k, v in case.arrays.items()}
                    out = cp.asnumpy(f(**device, **case.params))
                    _assert_close(self, out, cpu_reference(case.arrays, case.params))
