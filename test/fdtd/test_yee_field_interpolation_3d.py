"""Independent CPU reference, physical checks and backend tests for fdtd.yee_field_interpolation_3d."""
import math
import os
import unittest

import numpy as np

from emkernels.registry import get_operator
from emkernels.workloads import Case

OP = 'fdtd.yee_field_interpolation_3d'
_OFFSETS = {
    'E': ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5)),
    'H': ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)),
}


def cpu_reference(arrays, params):
    """Explicit float64 point/component/corner loop with floor-mod periodic indices."""
    field = arrays['field'].astype(np.float64, copy=False)
    points = arrays['points'].astype(np.float64, copy=False)
    kind = params.get('kind', 'E')
    offsets = _OFFSETS[kind]
    spacing = tuple(float(v) for v in params['spacing'])
    origin = tuple(float(v) for v in params['origin'])
    nx, ny, nz = field.shape[1:]
    N = points.shape[0]
    out = np.empty((3, N), dtype=np.float64)
    for q in range(N):
        px = float(points[q, 0])
        py = float(points[q, 1])
        pz = float(points[q, 2])
        for c in range(3):
            off_x, off_y, off_z = offsets[c]
            ux = (px - origin[0]) / spacing[0] - off_x
            uy = (py - origin[1]) / spacing[1] - off_y
            uz = (pz - origin[2]) / spacing[2] - off_z
            floor_x = math.floor(ux)
            floor_y = math.floor(uy)
            floor_z = math.floor(uz)
            fx = ux - floor_x
            fy = uy - floor_y
            fz = uz - floor_z
            i0 = floor_x % nx
            j0 = floor_y % ny
            k0 = floor_z % nz
            i1 = (i0 + 1) % nx
            j1 = (j0 + 1) % ny
            k1 = (k0 + 1) % nz
            total = 0.0
            for a in (0, 1):
                wx = fx if a else 1.0 - fx
                ii = i1 if a else i0
                for b in (0, 1):
                    wy = fy if b else 1.0 - fy
                    jj = j1 if b else j0
                    for d in (0, 1):
                        wz = fz if d else 1.0 - fz
                        kk = k1 if d else k0
                        total += wx * wy * wz * field[c, ii, jj, kk]
            out[c, q] = total
    return out.astype(arrays['field'].dtype)


def _case(name, field, points, spacing, origin, kind):
    return Case(name,
                {'field': np.ascontiguousarray(field),
                 'points': np.ascontiguousarray(points, dtype=field.dtype)},
                {'spacing': list(spacing), 'origin': list(origin), 'kind': kind})


def physical_checks():
    """Analytic interpolation checks independent of the candidate kernel."""
    spacing = (0.7, 1.1, 0.9)
    origin = (-1.2, 0.4, 2.5)

    # Constant field preservation for both E and H offsets.
    values = np.array([1.5, -2.25, 0.75], dtype=np.float64)
    for kind, seed in (('E', 410), ('H', 411)):
        shape = (3, 4, 5, 6)
        field = np.broadcast_to(values[:, None, None, None], shape).copy()
        rng = np.random.default_rng(seed)
        points = rng.uniform(-4.0, 4.0, size=(37, 3))
        expected = np.repeat(values[:, None], points.shape[0], axis=1)
        yield _case('interp-constant-' + kind, field, points, spacing, origin, kind), expected

    # Exact sample recovery at each component's own Yee position (unit spacing, zero origin).
    qs = ((2, 3, 4), (5, 6, 7), (7, 8, 9))
    sample_values = (1.5, -2.25, 3.75)
    unit_spacing = (1.0, 1.0, 1.0)
    zero_origin = (0.0, 0.0, 0.0)
    for kind in ('E', 'H'):
        shape = (3, 9, 10, 11)
        field = np.zeros(shape, dtype=np.float64)
        offsets = _OFFSETS[kind]
        points = np.empty((3, 3), dtype=np.float64)
        expected = np.zeros((3, 3), dtype=np.float64)
        for c in range(3):
            q = np.asarray(qs[c], dtype=np.float64)
            field[(c,) + qs[c]] = sample_values[c]
            points[c] = q + np.asarray(offsets[c], dtype=np.float64)
            expected[c, c] = sample_values[c]
        yield _case('interp-exact-sample-' + kind, field, points,
                    unit_spacing, zero_origin, kind), expected

    # One-dimensional midpoint average example from the task book (H, Hx offset).
    field = np.zeros((3, 4, 5, 6), dtype=np.float64)
    field[0, 0, 2, 3] = 2.0
    field[0, 1, 2, 3] = 6.0
    points = np.array([[0.5, 2.5, 3.5]], dtype=np.float64)
    expected = np.array([[4.0], [0.0], [0.0]], dtype=np.float64)
    yield _case('interp-midpoint-hand-example', field, points,
                unit_spacing, zero_origin, 'H'), expected

    # Multilinear reproduction on interior points with non-unit spacing and nonzero origin.
    shape = (3, 7, 8, 9)
    grid = np.indices(shape[1:], dtype=np.float64)
    const = np.array([0.5, -1.25, 2.0], dtype=np.float64)
    bx = np.array([0.3, -0.2, 0.4], dtype=np.float64)
    by = np.array([-0.4, 0.5, 0.1], dtype=np.float64)
    bz = np.array([0.25, 0.3, -0.35], dtype=np.float64)
    field = np.empty(shape, dtype=np.float64)
    for c in range(3):
        field[c] = const[c] + bx[c] * grid[0] + by[c] * grid[1] + bz[c] * grid[2]
    base_points = np.array([
        [2.25, 2.5, 3.75],
        [3.5, 4.25, 2.25],
        [1.75, 5.25, 4.5],
        [4.5, 1.75, 5.25],
    ], dtype=np.float64)
    points = np.asarray(origin)[None, :] + base_points * np.asarray(spacing)[None, :]
    for kind in ('E', 'H'):
        offsets = _OFFSETS[kind]
        expected = np.empty((3, base_points.shape[0]), dtype=np.float64)
        for q in range(base_points.shape[0]):
            for c in range(3):
                u = base_points[q] - np.asarray(offsets[c], dtype=np.float64)
                expected[c, q] = const[c] + bx[c] * u[0] + by[c] * u[1] + bz[c] * u[2]
        yield _case('interp-linear-' + kind, field, points, spacing, origin, kind), expected


def _validation_cases(dtype):
    shapes = ((1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1), (17, 19, 23))
    counts = (1, 257, 256, 255, 300)
    spacing = (0.7, 1.1, 0.9)
    origin = (-1.2, 0.4, 2.5)
    for i, spatial in enumerate(shapes):
        rng = np.random.default_rng(3100 + i)
        field = rng.uniform(-2.0, 2.0, size=(3,) + spatial).astype(dtype)
        N = counts[i]
        nx, ny, nz = spatial
        coords = rng.uniform(-2.0, 2.0, size=(N, 3))
        coords[:, 0] *= max(nx, 1)
        coords[:, 1] *= max(ny, 1)
        coords[:, 2] *= max(nz, 1)
        if N > 3:
            coords[0] = (0.5, 0.5, 0.5)
            coords[1] = (nx - 0.25, ny - 0.75, nz + 0.5)
            coords[2] = (-0.5, -1.0, -2.25)
            coords[3] = (float(nx), float(ny), float(nz))
        points = np.asarray(origin)[None, :] + coords * np.asarray(spacing)[None, :]
        for kind in ('E', 'H'):
            yield _case(f'shape-{spatial}-N{N}-{kind}-{np.dtype(dtype).name}',
                        field, points, spacing, origin, kind)


def _workload_case(n, N, seed, dtype, kind):
    rng = np.random.default_rng(seed)
    field = rng.uniform(-1.0, 1.0, size=(3, n, n, n)).astype(dtype)
    spacing = (0.7, 1.1, 0.9)
    origin = (0.0, 0.0, 0.0)
    coordinates = rng.uniform(-2.0, float(n) + 2.0, size=(N, 3))
    off0 = (0.5, 0.0, 0.0) if kind == 'E' else (0.0, 0.5, 0.5)
    special = np.array([
        [n // 2 + off0[0], n // 3 + off0[1], n // 4 + off0[2]],
        [0.0, 0.0, 0.0],
        [n - 1.0, n - 1.0, n - 1.0],
        [-0.5, -1.25, n + 0.75],
        [n + 0.25, -2.5, 1.5],
    ], dtype=np.float64)
    coordinates[:special.shape[0]] = special
    points = np.asarray(origin)[None, :] + coordinates * np.asarray(spacing)[None, :]
    return _case(f'workload-{n}-N{N}-{kind}-{np.dtype(dtype).name}-seed{seed}',
                 field, points, spacing, origin, kind)


class TestYeeFieldInterpolation(unittest.TestCase):
    def _check_numpy_case(self, case, expected, tol):
        self.assertIsInstance(case, Case)
        self.assertEqual(expected.dtype, case.arrays['field'].dtype)
        for key in ('default', 'numpy_roll'):
            out = get_operator(OP, 'numpy', key)(**case.arrays, **case.params)
            self.assertEqual(out.dtype, expected.dtype)
            self.assertEqual(out.shape, expected.shape)
            self.assertTrue(out.flags.c_contiguous)
            np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

    def test_numpy(self):
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype is np.float32 else 2e-12
            for case in _validation_cases(dtype):
                expected = cpu_reference(case.arrays, case.params)
                self._check_numpy_case(case, expected, tol)
        for case, expected in physical_checks():
            self._check_numpy_case(case, expected, 2e-12)

    def test_physical_checks(self):
        checks = list(physical_checks())
        self.assertTrue(checks)
        for case, expected in checks:
            self.assertIsInstance(case, Case)
            self.assertEqual(expected.dtype, np.float64)
            self.assertEqual(expected.shape, (3, case.arrays['points'].shape[0]))
            out = get_operator(OP, 'numpy')(**case.arrays, **case.params)
            np.testing.assert_allclose(out, expected, rtol=2e-12, atol=2e-12)

    def test_periodicity_duplicates_and_independence(self):
        rng = np.random.default_rng(720)
        spacing = np.array([0.6, 1.3, 0.8], dtype=np.float64)
        origin = np.array([-0.7, 2.1, -1.5], dtype=np.float64)
        shape = (3, 4, 5, 6)
        for dtype in (np.float32, np.float64):
            tol = 3e-5 if dtype is np.float32 else 2e-12
            field = rng.uniform(-2.0, 2.0, size=shape).astype(dtype)
            points = rng.uniform(-3.0, 3.0, size=(41, 3)).astype(dtype)
            for kind in ('E', 'H'):
                case = _case('periodic', field, points, tuple(spacing), tuple(origin), kind)
                out = get_operator(OP, 'numpy')(**case.arrays, **case.params)
                self.assertEqual(out.shape, (3, 41))
                self.assertTrue(out.flags.c_contiguous)
                self.assertFalse(np.shares_memory(out, field))
                self.assertFalse(np.shares_memory(out, points))
                domain = spacing * np.array(shape[1:], dtype=np.float64)
                for shift in ((1, 0, 0), (-2, 3, 1), (0, 0, -1)):
                    shifted = points.astype(np.float64) + np.asarray(shift) * domain
                    shifted_case = _case('periodic-shift', field, shifted.astype(dtype),
                                         tuple(spacing), tuple(origin), kind)
                    out_shifted = get_operator(OP, 'numpy')(**shifted_case.arrays, **shifted_case.params)
                    np.testing.assert_allclose(out_shifted, out, rtol=tol, atol=tol)
                duplicates = np.concatenate([points, points[[3, 7]], points[[3]]], axis=0)
                dup_case = _case('duplicates', field, duplicates, tuple(spacing), tuple(origin), kind)
                out_dup = get_operator(OP, 'numpy')(**dup_case.arrays, **dup_case.params)
                np.testing.assert_allclose(out_dup[:, 41], out[:, 3], rtol=tol, atol=tol)
                np.testing.assert_allclose(out_dup[:, 42], out[:, 7], rtol=tol, atol=tol)
                np.testing.assert_allclose(out_dup[:, 43], out[:, 3], rtol=tol, atol=tol)
                perm = rng.permutation(points.shape[0])
                perm_case = _case('permuted', field, points[perm], tuple(spacing), tuple(origin), kind)
                out_perm = get_operator(OP, 'numpy')(**perm_case.arrays, **perm_case.params)
                np.testing.assert_allclose(out_perm, out[:, perm], rtol=tol, atol=tol)
                field_before = field.tobytes()
                points_before = points.tobytes()
                get_operator(OP, 'numpy')(**case.arrays, **case.params)
                self.assertEqual(field.tobytes(), field_before)
                self.assertEqual(points.tobytes(), points_before)

    def test_contract(self):
        field = np.zeros((3, 2, 3, 4), dtype=np.float64)
        field[:] = 1.0
        points = np.array([[0.1, 0.2, 0.3], [-1.0, 2.0, 3.0]], dtype=np.float64)
        spacing = (0.7, 1.1, 0.9)
        origin = (0.0, 0.0, 0.0)
        func = get_operator(OP, 'numpy')
        good = {'field': field, 'points': points, 'spacing': spacing, 'origin': origin, 'kind': 'E'}

        bad_fields = [
            field.astype(np.float32),
            field.astype(np.int32),
            field.astype(np.float16),
            field.astype(np.complex128),
            np.zeros((2, 2, 3, 4), dtype=field.dtype),
            np.zeros((3, 2, 3), dtype=field.dtype),
            np.zeros((3, 0, 3, 4), dtype=field.dtype),
            field[..., ::-1],
        ]
        raw_field = np.empty(field.nbytes + 1, dtype=np.uint8)
        bad_fields.append(raw_field[1:].view(field.dtype).reshape(field.shape))
        for bad in bad_fields:
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'field': bad})

        bad_points = [
            points.astype(np.float32),
            points.astype(np.int32),
            np.zeros((2, 2), dtype=field.dtype),
            np.zeros((2, 1, 3), dtype=field.dtype),
            np.zeros((0, 3), dtype=field.dtype),
            points[:, ::-1],
        ]
        raw_points = np.empty(points.nbytes + 1, dtype=np.uint8)
        bad_points.append(raw_points[1:].view(field.dtype).reshape(points.shape))
        for bad in bad_points:
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'points': bad})

        for bad in ((0.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (np.nan, 1.0, 1.0),
                    (np.inf, 1.0, 1.0), (1.0, 1.0), (1.0, 1.0, 1.0, 1.0),
                    1.0, (True, 1.0, 1.0), ('1', 1.0, 1.0), (0.0, 0.0, 0.0)):
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'spacing': bad})
        f32_field = np.zeros((3, 2, 3, 4), dtype=np.float32)
        f32_points = np.zeros((2, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            func(field=f32_field, points=f32_points, spacing=(1e-330, 1.0, 1.0),
                 origin=origin, kind='E')
        for bad in ((np.nan, 0.0, 0.0), (np.inf, 0.0, 0.0), (0.0, 0.0),
                    (0.0, 0.0, 0.0, 0.0), 0.0, (False, 0.0, 0.0), ('0', 0.0, 0.0)):
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'origin': bad})
        for bad_kind in ('e', 'h', 'B', '', None, 0, b'E'):
            with self.assertRaises((TypeError, ValueError)):
                func(**{**good, 'kind': bad_kind})

        with self.assertRaises((TypeError, ValueError)):
            func(**good, backend='cpu')
        with self.assertRaises(ValueError):
            func(**good, implementation='missing')
        with self.assertRaises(ValueError):
            get_operator(OP, 'numpy', 'missing')
        with self.assertRaises((TypeError, ValueError)):
            func(**good, implementation='cuda_b256')

    def test_workloads(self):
        specs = ((32, 1024, 20261230), (64, 8192, 20261231), (128, 65536, 20261232))
        for n, N, seed in specs:
            for kind in ('E', 'H'):
                for dtype in (np.float32, np.float64):
                    case = _workload_case(n, N, seed, dtype, kind)
                    expected = cpu_reference(case.arrays, case.params)
                    tol = 3e-5 if dtype is np.float32 else 2e-12
                    out = get_operator(OP, 'numpy')(**case.arrays, **case.params)
                    self.assertEqual(out.shape, (3, N))
                    self.assertEqual(out.dtype, np.dtype(dtype))
                    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)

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
            for case in _validation_cases(dtype):
                check_case(case, cpu_reference(case.arrays, case.params))
        for case, expected in physical_checks():
            check_case(case, expected)
        for n, N, seed in ((32, 1024, 20261230), (64, 8192, 20261231)):
            for kind in ('E', 'H'):
                for dtype in (np.float32, np.float64):
                    case = _workload_case(n, N, seed, dtype, kind)
                    check_case(case, cpu_reference(case.arrays, case.params))


if __name__ == '__main__':
    unittest.main()
