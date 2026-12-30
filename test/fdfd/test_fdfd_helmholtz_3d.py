"""Independent double precision reference and physical limit checks."""
import os
import unittest

import numpy as np

from emkernels.workloads import make_case

OP = 'fdfd.fdfd_helmholtz_3d'
SHAPE = (2, 3, 5)


def _reference(a, p):
    z = a['u'][0] + 1j*a['u'][1]
    w = p['omega']
    result = w*p['mu']*(1j*a['sigma']-w*a['epsilon'])*z
    for axis, step in enumerate(p['spacing']):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        result -= np.diff(np.pad(z, pad, mode='wrap'), n=2, axis=axis)/step**2
    return np.stack([result.real, result.imag])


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
    case.params.update(omega=1., mu=1.)
    expected = np.stack([np.full(shape, -2.), np.zeros(shape)])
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
