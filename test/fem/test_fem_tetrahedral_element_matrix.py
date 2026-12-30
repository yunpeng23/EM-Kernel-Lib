"""Independent double precision reference and physical limit checks."""
import os
import unittest

import numpy as np

from emkernels.workloads import make_case

OP = 'fem.fem_tetrahedral_element_matrix'
SHAPE = (7,)


def _reference(a, p):
    g = a['grad'].transpose(2, 0, 1)
    return (g @ g.swapaxes(1, 2)).transpose(1, 2, 0) * a['volume'] * a['coefficient']


def cpu_reference(arrays, params):
    high = {k: v.astype(np.float64, copy=False) for k, v in arrays.items()}
    return _reference(high, params).astype(next(iter(arrays.values())).dtype)


def physical_checks():
    shape = SHAPE
    case = make_case(OP, shape, 'float64', 10)
    case.name = 'analytic-limit'
    a = case.arrays
    for v in a.values():
        v.fill(1)
    a['grad'][:] = np.vstack([-np.ones(3), np.eye(3)])[:, :, None]
    a['volume'].fill(1./6)
    k = np.array([[3,-1,-1,-1],[-1,1,0,0],[-1,0,1,0],[-1,0,0,1]])
    expected = np.repeat((k/6)[:, :, None], shape[0], axis=2)
    yield case, expected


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

    def test_contract(self):
        from emkernels.registry import get_operator
        case = make_case(OP, SHAPE, 'float32', 14)
        field = next(iter(case.arrays))
        v = case.arrays[field]
        for bad in (v.astype(np.int32), v[..., ::-1], v[..., :0]):
            with self.assertRaises((TypeError, ValueError)):
                get_operator(OP, 'numpy')(**{**case.arrays, field: bad}, **case.params)
