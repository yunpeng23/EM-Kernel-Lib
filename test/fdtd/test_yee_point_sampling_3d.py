"""Independent CPU reference, physical checks and backend tests for fdtd.yee_point_sampling_3d."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator
from emkernels.workloads import Case

OP = 'fdtd.yee_point_sampling_3d'


def cpu_reference(arrays, params):
    """Explicit per-point copy in storage precision with Python floor-mod indexing."""
    field = arrays['field']
    indices = arrays['indices']
    C, nx, ny, nz = field.shape
    N = indices.shape[0]
    out = np.empty((C, N), dtype=field.dtype)
    for p in range(N):
        i = int(indices[p, 0]) % nx
        j = int(indices[p, 1]) % ny
        k = int(indices[p, 2]) % nz
        for c in range(C):
            out[c, p] = field[c, i, j, k]
    return out


def _case(name, field, indices):
    return Case(name,
                {'field': np.ascontiguousarray(field),
                 'indices': np.ascontiguousarray(indices, dtype=np.int64)},
                {})


def physical_checks():
    """Analytic collection checks independent of the candidate kernels."""
    # Periodic hand example, including negative and out-of-range integer indices.
    field = np.zeros((3, 2, 3, 4), dtype=np.float64)
    field[1, 0, 0, 3] = 7.5
    field[0, 1, 2, 0] = -2.25
    field[2, 1, 1, 1] = 4.5
    indices = np.array([[2, 0, 3], [-1, -1, 4], [2, 0, 3], [1, 2, 0],
                        [3, 4, 5], [10, -8, 9]], dtype=np.int64)
    expected = np.array([
        [0.0, -2.25, 0.0, -2.25, 0.0, 0.0],
        [7.5, 0.0, 7.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 4.5, 0.0],
    ], dtype=np.float64)
    yield _case('sampling-periodic-hand-example', field, indices), expected

    # Axis length one and int64 extremes through floor-mod.
    field = np.array([10.0, 20.0, 30.0], dtype=np.float64).reshape(1, 1, 3, 1)
    i64min = np.iinfo(np.int64).min
    i64max = np.iinfo(np.int64).max
    indices = np.array([[-5, 0, 7], [0, 1, 0], [i64min, -1, i64max],
                        [123, 3, -999], [0, i64max, 0], [0, i64min, 0]], dtype=np.int64)
    expected = np.array([[10.0, 20.0, 30.0, 10.0, 20.0, 20.0]], dtype=np.float64)
    yield _case('sampling-unit-axes-int64-extremes', field, indices), expected

    # Component independence, duplicate indices and unordered points.
    field = np.zeros((3, 4, 5, 6), dtype=np.float64)
    field[0, 3, 4, 5] = 1.25
    field[1, 0, 0, 0] = -2.5
    field[2, 2, 2, 2] = 3.75
    indices = np.array([[3, 4, 5], [0, 0, 0], [2, 2, 2], [3, 4, 5], [7, 9, 11]], dtype=np.int64)
    expected = np.array([
        [1.25, 0.0, 0.0, 1.25, 1.25],
        [0.0, -2.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 3.75, 0.0, 0.0],
    ], dtype=np.float64)
    yield _case('sampling-component-order-duplicates', field, indices), expected


def _spatial_cases(dtype):
    shapes = ((1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1), (17, 19, 23))
    components = (1, 3, 2, 4, 3)
    counts = (1, 257, 256, 255, 300)
    for i, shape in enumerate(shapes):
        rng = np.random.default_rng(2100 + i)
        field = rng.uniform(-2.0, 2.0, size=(components[i],) + shape).astype(dtype)
        N = counts[i]
        indices = rng.integers(-10, 10, size=(N, 3), dtype=np.int64)
        indices[0] = (0, 0, 0)
        if N > 1:
            indices[1] = (shape[0] - 1, shape[1] - 1, shape[2] - 1)
        if N > 2:
            indices[2] = (shape[0], shape[1], shape[2])
        if N > 3:
            indices[3] = (-1, -1, -1)
        yield _case(f'shape-{shape}-C{components[i]}-N{N}-{np.dtype(dtype).name}',
                    field, indices)


def _workload_case(n, N, seed, dtype):
    rng = np.random.default_rng(seed)
    field = rng.uniform(-1.0, 1.0, size=(3, n, n, n)).astype(dtype)
    indices = rng.integers(0, n, size=(N, 3), dtype=np.int64)
    special = np.array([
        [0, 0, 0],
        [n - 1, n - 1, n - 1],
        [n, 0, n],
        [-1, -n - 1, n - 1],
        [3 * n, -2 * n - 1, n + 2],
    ], dtype=np.int64)
    indices[:special.shape[0]] = special
    return _case(f'workload-{n}-N{N}-{np.dtype(dtype).name}-seed{seed}', field, indices)


class TestYeePointSampling(unittest.TestCase):
    def test_numpy(self):
        for dtype in (np.float32, np.float64):
            for case in _spatial_cases(dtype):
                expected = cpu_reference(case.arrays, case.params)
                for key in ('default', 'numpy_roll'):
                    out = get_operator(OP, 'numpy', key)(**case.arrays, **case.params)
                    self.assertEqual(out.dtype, expected.dtype)
                    self.assertEqual(out.shape, expected.shape)
                    self.assertTrue(out.flags.c_contiguous)
                    np.testing.assert_array_equal(out, expected)

    def test_physical_checks(self):
        checks = list(physical_checks())
        self.assertTrue(checks)
        for case, expected in checks:
            self.assertIsInstance(case, Case)
            self.assertEqual(expected.dtype, np.float64)
            for key in ('default', 'numpy_roll'):
                out = get_operator(OP, 'numpy', key)(**case.arrays, **case.params)
                self.assertEqual(out.dtype, expected.dtype)
                self.assertEqual(out.shape, expected.shape)
                np.testing.assert_array_equal(out, expected)

    def test_duplicates_permutation_and_layout(self):
        rng = np.random.default_rng(710)
        for dtype in (np.float32, np.float64):
            field = rng.uniform(-2.0, 2.0, size=(3, 5, 6, 7)).astype(dtype)
            indices = rng.integers(-20, 20, size=(73, 3), dtype=np.int64)
            indices[10] = indices[3]
            indices[50] = indices[3]
            indices_case = _case('duplicates', field, indices)
            out = get_operator(OP, 'numpy')(**indices_case.arrays)
            self.assertEqual(out.shape, (3, 73))
            self.assertEqual(out.dtype, field.dtype)
            self.assertTrue(out.flags.c_contiguous)
            self.assertFalse(np.shares_memory(out, field))
            self.assertFalse(np.shares_memory(out, indices))
            np.testing.assert_array_equal(out[:, 10], out[:, 3])
            np.testing.assert_array_equal(out[:, 50], out[:, 3])

            perm = rng.permutation(73)
            permuted = _case('permuted', field, indices[perm])
            out_perm = get_operator(OP, 'numpy')(**permuted.arrays)
            np.testing.assert_array_equal(out_perm, out[:, perm])

            field_before = field.tobytes()
            indices_before = indices.tobytes()
            get_operator(OP, 'numpy')(**indices_case.arrays)
            self.assertEqual(field.tobytes(), field_before)
            self.assertEqual(indices.tobytes(), indices_before)

    def test_special_value_bit_patterns(self):
        for dtype, bits in ((np.float32, np.uint32), (np.float64, np.uint64)):
            if dtype is np.float32:
                patterns = np.array([0x7FC00001, 0x7F800000, 0xFF800000, 0x80000000, 0x3F800000],
                                    dtype=bits)
            else:
                patterns = np.array([0x7FF8000000000001, 0x7FF0000000000000, 0xFFF0000000000000,
                                     0x8000000000000000, 0x3FF0000000000000], dtype=bits)
            field = np.zeros((1, 2, 2, 2), dtype=dtype)
            field.view(bits).reshape(-1)[:patterns.size] = patterns
            coords = []
            for flat in range(patterns.size):
                i, rem = divmod(flat, 4)
                j, k = divmod(rem, 2)
                coords.append((i, j, k))
            case = _case('bits-' + np.dtype(dtype).name, field, np.array(coords, dtype=np.int64))
            out = get_operator(OP, 'numpy')(**case.arrays)
            np.testing.assert_array_equal(out.view(bits)[0], patterns)

    def test_contract(self):
        field = np.zeros((3, 2, 3, 4), dtype=np.float64)
        field[:] = 1.0
        indices = np.array([[0, 0, 0], [-1, 2, 3]], dtype=np.int64)
        func = get_operator(OP, 'numpy')
        good = {'field': field, 'indices': indices}

        bad_fields = [
            field.astype(np.int32),
            field.astype(np.float16),
            field.astype(np.complex64),
            field[0],
            np.zeros((3, 0, 3, 4), dtype=field.dtype),
            np.zeros((0, 2, 3, 4), dtype=field.dtype),
            field[..., ::-1],
        ]
        raw_field = np.empty(field.nbytes + 1, dtype=np.uint8)
        unaligned_field = raw_field[1:].view(field.dtype).reshape(field.shape)
        bad_fields.append(unaligned_field)
        for bad in bad_fields:
            with self.assertRaises((TypeError, ValueError)):
                func(field=bad, indices=indices)

        bad_indices = [
            indices.astype(np.int32),
            indices.astype(np.float32),
            indices.astype(np.float64),
            np.zeros((2, 2), dtype=np.int64),
            np.zeros((2, 1, 3), dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64),
            indices[:, ::-1],
            [[0, 0, 0], [1, 1, 1]],
        ]
        raw_indices = np.empty(indices.nbytes + 1, dtype=np.uint8)
        unaligned_indices = raw_indices[1:].view(np.int64).reshape(indices.shape)
        bad_indices.append(unaligned_indices)
        for bad in bad_indices:
            with self.assertRaises((TypeError, ValueError)):
                func(field=field, indices=bad)

        with self.assertRaises((TypeError, ValueError)):
            func(**good, backend='cpu')
        with self.assertRaises(ValueError):
            func(**good, implementation='missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')
        with self.assertRaises((TypeError, ValueError)):
            func(field=field, indices=indices, backend='numpy', implementation='cuda_b256')

    def test_workloads(self):
        specs = ((32, 1024, 20261230), (64, 8192, 20261231), (128, 65536, 20261232))
        for n, N, seed in specs:
            for dtype in (np.float32, np.float64):
                case = _workload_case(n, N, seed, dtype)
                expected = cpu_reference(case.arrays, case.params)
                tol = 3e-5 if dtype is np.float32 else 2e-12
                out = get_operator(OP, 'numpy')(**case.arrays, **case.params)
                self.assertEqual(out.shape, (3, N))
                self.assertEqual(out.dtype, np.dtype(dtype))
                np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)
                np.testing.assert_array_equal(out, expected)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
        import cupy as cp
        stream = cp.cuda.Stream(non_blocking=True)

        def check_case(case, expected):
            tol = 3e-5 if case.arrays['field'].dtype == np.float32 else 2e-12
            with stream:
                arrays = {k: cp.asarray(v) for k, v in case.arrays.items()}
                snapshots = {k: v.copy() for k, v in arrays.items()}
                for key in ('default', 'cuda_b256'):
                    out = get_operator(OP, 'cuda', key)(**arrays, **case.params)
                    stream.synchronize()
                    self.assertEqual(out.dtype, expected.dtype)
                    self.assertEqual(out.shape, expected.shape)
                    self.assertTrue(out.flags.c_contiguous)
                    self.assertFalse(any(cp.may_share_memory(out, v) for v in arrays.values()))
                    np.testing.assert_allclose(out.get(), expected, rtol=tol, atol=tol)
                    for name in arrays:
                        np.testing.assert_array_equal(arrays[name].get(), snapshots[name].get())

        for dtype in (np.float32, np.float64):
            for case in _spatial_cases(dtype):
                check_case(case, cpu_reference(case.arrays, case.params))
        for case, expected in physical_checks():
            check_case(case, expected)
        for n, N, seed in ((32, 1024, 20261230), (64, 8192, 20261231)):
            for dtype in (np.float32, np.float64):
                case = _workload_case(n, N, seed, dtype)
                check_case(case, cpu_reference(case.arrays, case.params))


if __name__ == '__main__':
    unittest.main()
