"""Independent bit-exact CPU reference, physics cases and mask coverage for PMC boundary."""
import os
import unittest

import numpy as np

from emkernels.workloads import Case

OP = 'fdtd.yee_pmc_boundary_3d'
SHAPE = (2, 3, 5)


def _reference(field, faces):
    """Independent reference: build face membership on the stored index grid."""
    field = np.asarray(field)
    if field.ndim != 4 or field.shape[0] != 3:
        raise ValueError('expected field with shape (3,nx,ny,nz)')
    nx, ny, nz = field.shape[1:]
    mask = int(faces)
    out = field.copy()
    xface = np.zeros((nx, ny, nz), dtype=bool)
    yface = np.zeros((nx, ny, nz), dtype=bool)
    zface = np.zeros((nx, ny, nz), dtype=bool)
    if mask & 1:
        xface[0, :, :] = True
    if mask & 2:
        xface[-1, :, :] = True
    if mask & 4:
        yface[:, 0, :] = True
    if mask & 8:
        yface[:, -1, :] = True
    if mask & 16:
        zface[:, :, 0] = True
    if mask & 32:
        zface[:, :, -1] = True
    # PMC: n x H = 0, zero the two tangential H components on active faces.
    out[0][yface | zface] = 0
    out[1][xface | zface] = 0
    out[2][xface | yface] = 0
    return out


def cpu_reference(arrays, params):
    return _reference(arrays['field'], int(params['faces']))


def _pattern_field(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    field = rng.uniform(-1.0, 1.0, (3, *shape)).astype(dtype)
    special = np.array([0.0, -0.0, 1.0, -2.5, 3.25, -7.5], dtype=dtype)
    flat = field.reshape(-1)
    count = min(flat.size, special.size)
    flat[:count] = special[:count]
    return field


def physical_checks():
    shape = SHAPE
    field = np.empty((3, *shape), dtype=np.float64)
    field[0].fill(1.0)
    field[1].fill(2.0)
    field[2].fill(3.0)

    expected = field.copy()
    expected[1, -1] = 0.0
    expected[2, -1] = 0.0
    yield Case('pmc-x-plus-constant', {'field': field.copy()}, {'faces': 2}), expected

    expected = field.copy()
    expected[0, :, 0, :] = 0.0
    expected[2, :, 0, :] = 0.0
    yield Case('pmc-y-minus-constant', {'field': field.copy()}, {'faces': 4}), expected

    expected = field.copy()
    expected[0, :, :, 0] = 0.0
    expected[1, :, :, 0] = 0.0
    expected[0, :, -1, :] = 0.0
    expected[2, :, -1, :] = 0.0
    yield Case('pmc-z-minus-y-plus-union', {'field': field.copy()}, {'faces': 24}), expected

    seedcase = _pattern_field(shape, np.float64, 13)
    yield Case('pmc-mask-zero-identity', {'field': seedcase.copy()}, {'faces': 0}), seedcase.copy()

    corner = np.array([[[1.0, -1.0]], [[2.0, -2.0]], [[3.0, -3.0]]], dtype=np.float64).reshape(3, 1, 1, 2)
    yield (Case('pmc-all-faces-1x1x2', {'field': corner.copy()}, {'faces': 63}),
           np.zeros_like(corner))


def _bit_exact(actual, expected):
    return (actual.dtype == expected.dtype and actual.shape == expected.shape
            and np.ascontiguousarray(actual).tobytes() == np.ascontiguousarray(expected).tobytes())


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

    def test_all_masks_degenerate_bit_exact(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        shapes = [(1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1), (2, 3, 4), (4, 3, 2)]
        for dtype in (np.float32, np.float64):
            for shape in shapes:
                for faces in range(64):
                    field = _pattern_field(shape, dtype, 700 + faces)
                    before = field.tobytes()
                    actual = f(field=field, faces=faces)
                    expected = _reference(field, faces)
                    msg = f'faces={faces} shape={shape} dtype={np.dtype(dtype).name}'
                    self.assertTrue(_bit_exact(actual, expected), msg)
                    self.assertEqual(field.tobytes(), before, 'input was modified: ' + msg)
                    self.assertFalse(np.shares_memory(actual, field), msg)
        field = _pattern_field((2, 3, 4), np.float32, 77)
        self.assertTrue(_bit_exact(f(field=field), f(field=field, faces=63)))

    def test_contract(self):
        from emkernels.registry import get_operator
        f = get_operator(OP, 'numpy')
        base = _pattern_field((2, 3, 4), np.float32, 7)
        for faces in (0, 63, np.int64(5)):
            self.assertTrue(_bit_exact(f(field=base, faces=faces), _reference(base, int(faces))))
        for bad_faces in (-1, 64, 1.5, True, '63'):
            with self.assertRaises((TypeError, ValueError)):
                f(field=base, faces=bad_faces)
        for bad in (base.astype(np.int32), base[..., ::-1], base[..., :0],
                    base[:2], base.transpose(0, 1, 3, 2), base.reshape(3, 6, 4)):
            with self.assertRaises((TypeError, ValueError)):
                f(field=bad, faces=63)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_all_masks_degenerate_cuda(self):
        import cupy as cp
        from emkernels.registry import get_operator
        f = get_operator(OP, 'cuda')
        stream = cp.cuda.Stream(non_blocking=True)
        for dtype in (np.float32, np.float64):
            for shape in ((1, 1, 1), (1, 2, 3), (5, 3, 4)):
                for faces in range(64):
                    host = _pattern_field(shape, dtype, 900 + faces)
                    with stream:
                        inp = cp.asarray(host)
                        out = f(field=inp, faces=faces)
                    stream.synchronize()
                    actual = cp.asnumpy(out)
                    self.assertTrue(_bit_exact(actual, _reference(host, faces)),
                                    f'faces={faces} shape={shape} dtype={np.dtype(dtype).name}')
                    self.assertTrue(np.array_equal(cp.asnumpy(inp), host))
                    self.assertFalse(cp.may_share_memory(out, inp))

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_benchmark_bit_exact(self):
        import cupy as cp
        from emkernels.registry import get_operator
        from emkernels.workloads import make_case
        f = get_operator(OP, 'cuda')
        for dtype in ('float32', 'float64'):
            for i, size in enumerate((32, 64, 128)):
                case = make_case(OP, (size,) * 3, dtype, 20261230 + i)
                data = cp.asarray(case.arrays['field'])
                out = f(data)
                self.assertTrue(_bit_exact(out.get(), cpu_reference(case.arrays, case.params)))
                self.assertTrue(_bit_exact(f(out, faces=63).get(), out.get()))


class PublicEntry(unittest.TestCase):
    def test_public_binding(self):
        from emkernels import fdtd
        from emkernels.registry import registration
        self.assertIs(getattr(fdtd, OP.split('.')[1]), registration(OP).call)
