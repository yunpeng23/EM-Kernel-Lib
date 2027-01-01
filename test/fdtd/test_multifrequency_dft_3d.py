"""Independent double precision reference, physical checks and API tests."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator, list_implementations, list_operators
from emkernels.workloads import Case, DTYPES, make_case, validation_cases

OP = 'fdtd.multifrequency_dft_3d'
SINGLE = 'fdtd.fdtd_dft_accumulation_3d'


def _reference(a, p):
    acc = np.asarray(a['acc'], dtype=np.float64)
    sample = np.asarray(a['sample'], dtype=np.float64)
    phase = np.asarray(a['phase'], dtype=np.float64)
    out = np.empty(acc.shape, dtype=np.float64)
    for k in range(phase.shape[0]):
        c = np.cos(phase[k])
        s = np.sin(phase[k])
        out[0, k] = acc[0, k] + sample * c
        out[1, k] = acc[1, k] - sample * s
    return out


def cpu_reference(arrays, params):
    dtype = np.dtype(arrays['acc'].dtype)
    return _reference(arrays, params).astype(dtype, copy=True)


def _case(name, arrays):
    return Case(name, arrays, {})


def physical_checks():
    shape = (2, 3, 5)
    acc = np.zeros((2, 2) + shape, dtype=np.float64)
    sample = np.full(shape, 2.0, dtype=np.float64)
    phase = np.array([0.0, np.pi / 2], dtype=np.float64)
    expected = np.zeros_like(acc)
    expected[0, 0] = 2.0
    expected[1, 1] = -2.0
    yield _case('analytic-hand-k2', {'acc': acc, 'sample': sample, 'phase': phase}), expected

    shape = (1, 2, 3)
    acc = np.zeros((2, 4) + shape, dtype=np.float64)
    sample = np.ones(shape, dtype=np.float64)
    phase = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2], dtype=np.float64)
    expected = np.zeros_like(acc)
    expected[0, 0] = 1.0
    expected[1, 1] = -1.0
    expected[0, 2] = -1.0
    expected[1, 3] = 1.0
    yield _case('analytic-quadrants-k4', {'acc': acc, 'sample': sample, 'phase': phase}), expected

    shape = (1, 1, 1)
    acc = np.zeros((2, 1) + shape, dtype=np.float64)
    acc[0, 0, 0, 0, 0] = 0.5
    acc[1, 0, 0, 0, 0] = -0.25
    sample = np.zeros(shape, dtype=np.float64)
    phase = np.array([-1.3], dtype=np.float64)
    yield _case('zero-sample-k1', {'acc': acc, 'sample': sample, 'phase': phase}), acc.copy()

    shape = (3, 1, 5)
    acc = np.arange(30, dtype=np.float64).reshape((2, 1) + shape) / 7.0
    sample = (np.arange(15, dtype=np.float64).reshape(shape) - 7.0) / 5.0
    phase = np.array([-2.4], dtype=np.float64)
    expected = np.empty_like(acc)
    c, s = np.cos(phase[0]), np.sin(phase[0])
    expected[0, 0] = acc[0, 0] + sample * c
    expected[1, 0] = acc[1, 0] - sample * s
    yield _case('single-bin-general', {'acc': acc, 'sample': sample, 'phase': phase}), expected

    shape = (2, 1, 3)
    acc = np.zeros((2, 1) + shape, dtype=np.float64)
    sample = np.ones(shape, dtype=np.float64)
    phase = np.array([2.0 * np.pi + np.pi / 6.0], dtype=np.float64)
    expected = np.zeros_like(acc)
    expected[0, 0] = np.cos(np.pi / 6.0)
    expected[1, 0] = -np.sin(np.pi / 6.0)
    yield _case('periodic-phase-k1', {'acc': acc, 'sample': sample, 'phase': phase}), expected


def _local_cases():
    specs = [
        ((1, 1, 1), 1, 100),
        ((1, 2, 3), 2, 101),
        ((3, 1, 5), 3, 102),
        ((5, 7, 1), 4, 103),
        ((17, 19, 23), 5, 104),
    ]
    cases = []
    for dtype in (np.float32, np.float64):
        for shape, k, seed in specs:
            rng = np.random.default_rng(seed)
            arrays = {
                'acc': rng.uniform(-1, 1, (2, k) + shape).astype(dtype),
                'sample': rng.uniform(-1, 1, shape).astype(dtype),
                'phase': rng.uniform(-np.pi, np.pi, k).astype(dtype),
            }
            cases.append(Case(f'{shape}/k={k}/{np.dtype(dtype).name}', arrays, {}))
    return cases


def _validation_cases():
    if OP not in DTYPES:
        return []
    return validation_cases(OP)


def _tolerances(dtype):
    return (3e-5, 3e-5) if np.dtype(dtype) == np.float32 else (2e-12, 2e-12)


def _as_dtype(case, dtype):
    return Case(case.name, {k: v.astype(dtype, copy=True)
                            for k, v in case.arrays.items()}, dict(case.params))


class OperatorTest(unittest.TestCase):
    def test_numpy_reference(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        for case in _local_cases() + _validation_cases():
            dtype = case.arrays['acc'].dtype
            rtol, atol = _tolerances(dtype)
            expected = cpu_reference(case.arrays, case.params)
            before = {k: v.copy() for k, v in case.arrays.items()}
            for key in ['default', *list_implementations(OP, 'numpy')]:
                call = get_operator(OP, 'numpy', key)
                out = call(**case.arrays, **case.params)
                self.assertEqual(out.shape, expected.shape)
                self.assertEqual(out.dtype, dtype)
                self.assertTrue(out.flags.c_contiguous)
                self.assertTrue(np.isfinite(out).all())
                self.assertFalse(np.shares_memory(out, case.arrays['acc']))
                self.assertFalse(np.shares_memory(out, case.arrays['sample']))
                self.assertFalse(np.shares_memory(out, case.arrays['phase']))
                np.testing.assert_allclose(out, expected, rtol=rtol, atol=atol)
                for name in case.arrays:
                    np.testing.assert_array_equal(case.arrays[name], before[name])

    def test_numpy_physical(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        for case, expected in physical_checks():
            for dtype in (np.float32, np.float64):
                c = _as_dtype(case, dtype)
                exp = np.asarray(expected, dtype=dtype)
                rtol, atol = _tolerances(dtype)
                for key in ['default', *list_implementations(OP, 'numpy')]:
                    out = get_operator(OP, 'numpy', key)(**c.arrays, **c.params)
                    np.testing.assert_allclose(out, exp, rtol=rtol, atol=atol)

    def test_k1_matches_single_frequency(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        single = get_operator(SINGLE, 'numpy')
        for dtype in (np.float32, np.float64):
            rtol, atol = _tolerances(dtype)
            for shape in ((1, 1, 1), (3, 1, 5), (17, 19, 23)):
                rng = np.random.default_rng(321)
                acc = rng.uniform(-1, 1, (2, 1) + shape).astype(dtype)
                sample = rng.uniform(-1, 1, shape).astype(dtype)
                phase = np.array([rng.uniform(-np.pi, np.pi)], dtype=dtype)
                multi = get_operator(OP, 'numpy')(acc, sample, phase)
                ref = single(acc[:, 0], sample, float(phase[0]))
                np.testing.assert_allclose(multi[:, 0], ref, rtol=rtol, atol=atol)

    def test_per_bin_independence(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        fn = get_operator(OP, 'numpy')
        for k in (2, 3, 4, 5):
            rng = np.random.default_rng(410 + k)
            shape = (4, 3, 5)
            acc = rng.uniform(-1, 1, (2, k) + shape)
            sample = rng.uniform(-1, 1, shape)
            phase = rng.uniform(-np.pi, np.pi, k)
            base = fn(acc, sample, phase)
            j = k // 2
            changed_phase = phase.copy()
            changed_phase[j] += 0.7
            out_phase = fn(acc, sample, changed_phase)
            changed_acc = acc.copy()
            changed_acc[:, j] += 0.25
            out_acc = fn(changed_acc, sample, phase)
            for label, out in (('phase', out_phase), ('acc', out_acc)):
                for other in range(k):
                    if other == j:
                        self.assertFalse(
                            np.array_equal(out[0, other], base[0, other]) and
                            np.array_equal(out[1, other], base[1, other]),
                            msg=f'{label} change did not affect bin {j}')
                    else:
                        np.testing.assert_array_equal(out[0, other], base[0, other])
                        np.testing.assert_array_equal(out[1, other], base[1, other])

    def test_hand_multistep_and_single_crosscheck(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        shape = (2, 3, 2)
        acc = np.zeros((2, 2) + shape, dtype=np.float64)
        sample = np.full(shape, 2.0, dtype=np.float64)
        phase = np.array([0.0, np.pi / 2], dtype=np.float64)
        fn = get_operator(OP, 'numpy')
        first = fn(acc, sample, phase)
        expected1 = np.zeros_like(acc)
        expected1[0, 0] = 2.0
        expected1[1, 1] = -2.0
        np.testing.assert_allclose(first, expected1, rtol=2e-12, atol=2e-12)
        second = fn(first, sample, phase)
        expected2 = np.zeros_like(acc)
        expected2[0, 0] = 4.0
        expected2[1, 1] = -4.0
        np.testing.assert_allclose(second, expected2, rtol=2e-12, atol=2e-12)
        single = get_operator(SINGLE, 'numpy')
        for k in range(2):
            step = acc[:, k].copy()
            for _ in range(2):
                step = single(step, sample, float(phase[k]))
            np.testing.assert_allclose(second[:, k], step, rtol=2e-12, atol=2e-12)

    def test_zero_linear_and_sign(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        rng = np.random.default_rng(777)
        shape = (3, 2, 5)
        acc = rng.uniform(-1, 1, (2, 4) + shape)
        sample = rng.uniform(0.1, 1.0, shape)
        phase = np.array([0.0, np.pi / 2, -np.pi / 2, np.pi], dtype=np.float64)
        fn = get_operator(OP, 'numpy')
        zero = fn(acc, np.zeros_like(sample), phase)
        np.testing.assert_array_equal(zero, acc)
        out = fn(acc, sample, phase)
        self.assertTrue(np.all(out[1, 1] - acc[1, 1] < 0))
        self.assertTrue(np.all(out[1, 2] - acc[1, 2] > 0))
        out_scaled = fn(2 * acc, 2 * sample, phase)
        np.testing.assert_allclose(out_scaled, 2 * out, rtol=2e-12, atol=2e-12)
        out_sum = fn(acc + acc, sample, phase)
        np.testing.assert_allclose(out_sum, acc + out, rtol=2e-12, atol=2e-12)

    def test_phase_range_and_non_power_k(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        rng = np.random.default_rng(778)
        shape = (3, 1, 5)
        k = 3
        acc = rng.uniform(-1, 1, (2, k) + shape)
        sample = rng.uniform(-1, 1, shape)
        phase = np.array([-2 * np.pi, -1.0, 2 * np.pi + 0.3], dtype=np.float64)
        arrays = {'acc': acc, 'sample': sample, 'phase': phase}
        out = get_operator(OP, 'numpy')(acc, sample, phase)
        np.testing.assert_allclose(out, cpu_reference(arrays, {}), rtol=2e-12, atol=2e-12)

    def test_contract(self):
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        rng = np.random.default_rng(888)
        shape = (2, 3, 5)
        k = 4
        good = {
            'acc': rng.uniform(-1, 1, (2, k) + shape).astype(np.float32),
            'sample': rng.uniform(-1, 1, shape).astype(np.float32),
            'phase': rng.uniform(-np.pi, np.pi, k).astype(np.float32),
        }
        fn = get_operator(OP, 'numpy')

        def expect_error(exc, **overrides):
            arrays = {**good, **overrides}
            before = {name: value.copy() for name, value in arrays.items()
                      if isinstance(value, np.ndarray)}
            with self.assertRaises(exc):
                fn(**arrays)
            for name, value in before.items():
                np.testing.assert_array_equal(arrays[name], value)

        for name in ('acc', 'sample', 'phase'):
            expect_error(TypeError, **{name: good[name].astype(np.int32)})
            expect_error(TypeError, **{name: good[name].astype(np.complex64)})
        expect_error(TypeError, sample=good['sample'].astype(np.float64))
        expect_error(TypeError, phase=good['phase'].astype(np.float64))
        expect_error(TypeError, phase=good['phase'].tolist())
        expect_error(TypeError, phase=np.float32(0.5))

        expect_error(ValueError, acc=good['acc'][None])
        expect_error(ValueError, acc=good['acc'][:1])
        expect_error(ValueError, acc=good['acc'][:, :0])
        expect_error(ValueError, acc=good['acc'][..., :0])
        expect_error(ValueError, sample=good['sample'][:-1])
        expect_error(ValueError, phase=good['phase'][:-1])
        expect_error(ValueError, phase=good['phase'][:, None])

        expect_error(ValueError, acc=good['acc'][..., ::-1])
        expect_error(ValueError, sample=good['sample'][..., ::-1])
        expect_error(ValueError, phase=good['phase'][::-1])
        raw = np.zeros(good['acc'].nbytes + 1, dtype=np.uint8)
        unaligned = raw[1:].view(good['acc'].dtype).reshape(good['acc'].shape)
        expect_error(ValueError, acc=unaligned)

        with self.assertRaises(ValueError):
            fn(**good, backend='cpu')
        with self.assertRaises(ValueError):
            fn(**good, implementation='missing')
        with self.assertRaises(ValueError):
            fn(**good, backend='numpy', implementation='cuda_b256')
        with self.assertRaises(ValueError):
            get_operator(OP, 'cuda', 'missing')

    def test_workloads_make_case(self):
        if OP not in DTYPES:
            self.skipTest('workloads.py integration is not present yet')
        for dtype in ('float32', 'float64'):
            case = make_case(OP, (4, 5, 6), dtype, 20261230)
            self.assertEqual(case.params, {})
            self.assertEqual(set(case.arrays), {'acc', 'sample', 'phase'})
            self.assertEqual(case.arrays['acc'].shape, (2, 4, 4, 5, 6))
            self.assertEqual(case.arrays['sample'].shape, (4, 5, 6))
            self.assertEqual(case.arrays['phase'].shape, (4,))
            for name in ('acc', 'sample', 'phase'):
                self.assertEqual(case.arrays[name].dtype, np.dtype(dtype))
                self.assertTrue(np.isfinite(case.arrays[name]).all())
            out = get_operator(OP, 'numpy')(**case.arrays, **case.params)
            tol = 3e-5 if dtype == 'float32' else 2e-12
            np.testing.assert_allclose(out, cpu_reference(case.arrays, case.params),
                                       rtol=tol, atol=tol)

    def run_validation(self, backend):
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

        if OP not in list_operators() or OP not in DTYPES:
            self.skipTest('operator is not registered yet')
        device = Adapter()
        if backend == 'cuda':
            import cupy as cp
            device.xp = cp
        for candidate in candidates(OP, device):
            validate(candidate, OP, device)

    def test_validation_numpy(self):
        self.run_validation('numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_validation_cuda(self):
        import cupy as cp
        with cp.cuda.Stream(non_blocking=True):
            self.run_validation('cuda')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_reference(self):
        import cupy as cp
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        stream = cp.cuda.Stream(non_blocking=True)
        for case in _local_cases() + _validation_cases():
            dtype = case.arrays['acc'].dtype
            rtol, atol = _tolerances(dtype)
            expected = cpu_reference(case.arrays, case.params)
            host = {name: value.copy() for name, value in case.arrays.items()}
            with stream:
                arrays = {name: cp.asarray(value) for name, value in case.arrays.items()}
                for key in ['default', *list_implementations(OP, 'cuda')]:
                    call = get_operator(OP, 'cuda', key)
                    out = call(**arrays, **case.params)
                    stream.synchronize()
                    self.assertEqual(out.shape, expected.shape)
                    self.assertEqual(out.dtype, expected.dtype)
                    self.assertFalse(any(cp.may_share_memory(out, a)
                                         for a in arrays.values()))
                    actual = cp.asnumpy(out)
                    self.assertTrue(np.isfinite(actual).all())
                    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
                for name, value in arrays.items():
                    np.testing.assert_array_equal(cp.asnumpy(value), host[name])

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_physical(self):
        import cupy as cp
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        stream = cp.cuda.Stream(non_blocking=True)
        for case, expected in physical_checks():
            for dtype in (np.float32, np.float64):
                c = _as_dtype(case, dtype)
                exp = np.asarray(expected, dtype=dtype)
                rtol, atol = _tolerances(dtype)
                with stream:
                    arrays = {name: cp.asarray(value) for name, value in c.arrays.items()}
                    for key in ['default', *list_implementations(OP, 'cuda')]:
                        out = get_operator(OP, 'cuda', key)(**arrays, **c.params)
                        stream.synchronize()
                        actual = cp.asnumpy(out)
                        self.assertEqual(actual.dtype, exp.dtype)
                        np.testing.assert_allclose(actual, exp, rtol=rtol, atol=atol)

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda_contract(self):
        import cupy as cp
        if OP not in list_operators():
            self.skipTest('operator is not registered yet')
        rng = np.random.default_rng(889)
        shape = (2, 3, 5)
        k = 4
        acc = cp.asarray(rng.uniform(-1, 1, (2, k) + shape).astype(np.float32))
        sample = cp.asarray(rng.uniform(-1, 1, shape).astype(np.float32))
        phase = cp.asarray(rng.uniform(-np.pi, np.pi, k).astype(np.float32))
        call = get_operator(OP, 'cuda')
        bad_calls = [
            lambda: call(acc[..., ::-1], sample, phase),
            lambda: call(acc, sample[..., ::-1], phase),
            lambda: call(acc, sample, phase[::-1]),
            lambda: call(acc.astype(cp.float64), sample, phase),
            lambda: call(acc, sample.astype(cp.float64), phase),
            lambda: call(acc, sample, phase.astype(cp.float64)),
            lambda: call(acc, sample, phase[:-1]),
            lambda: call(acc[:, :, :, :, :0], sample, phase),
            lambda: call(acc, sample, np.asarray(cp.asnumpy(phase))),
        ]
        for invoke in bad_calls:
            with self.assertRaises((TypeError, ValueError)):
                invoke()


if __name__ == '__main__':
    unittest.main()
