"""Independent periodic forward-difference oracle and device checks."""
import unittest
import numpy as np
from ...ops.fdtd import yee_magnetic_field_update_3d as call

def cpu_reference(e, h, mu, spacing, dt):
    out = np.empty_like(h)
    def forward(a, axis, step):
        v = np.moveaxis(a, axis, 0)
        d = np.empty(v.shape, dtype=np.float64)
        np.subtract(v[1:], v[:-1], out=d[:-1], dtype=np.float64)
        np.subtract(v[0], v[-1], out=d[-1], dtype=np.float64)
        return np.moveaxis(d / step, 0, axis)
    for c in range(3):
        b, d = (c+1)%3, (c+2)%3
        curl = forward(e[d], b, spacing[b]) - forward(e[b], d, spacing[d])
        out[c] = h[c].astype(np.float64) - dt*curl/mu[c]
    return out

class TestMagnetic(unittest.TestCase):
    def test_cuda(self):
        import cupy as cp
        from ...registry import get_operator
        rng = np.random.default_rng(42)
        for dtype in (np.float32, np.float64):
            for shape in ((1,1,1),(1,2,3),(3,1,5),(5,7,1),(17,19,23)):
                e = rng.normal(size=(3,*shape)).astype(dtype)
                h = rng.normal(size=e.shape).astype(dtype)
                mu = rng.uniform(1,4,size=e.shape).astype(dtype)
                expected = cpu_reference(e,h,mu,(.7,1.1,.9),.04)
                stream = cp.cuda.Stream(non_blocking=True)
                with stream:
                    a,b,m = map(cp.asarray,(e,h,mu))
                    out = get_operator('fdtd.yee_magnetic_field_update_3d','cuda')(a,b,m,(.7,1.1,.9),.04)
                    stream.synchronize()
                    tol = 3e-5 if dtype == np.float32 else 2e-12
                    np.testing.assert_allclose(out.get(), expected, rtol=tol, atol=tol)
                    np.testing.assert_array_equal(a.get(), e)
                    np.testing.assert_array_equal(b.get(), h)
                    self.assertNotEqual(out.data.ptr,b.data.ptr)

    def test_fourier_and_boundaries(self):
        import cupy as cp
        shape=(5,7,9)
        grid=np.indices(shape)
        for axis in range(3):
            for field in range(3):
                e=np.zeros((3,*shape),dtype=np.float64)
                h=np.zeros_like(e)
                mu=np.full_like(e,2.)
                phase=2*np.pi*grid[axis]/shape[axis]
                e[field]=np.sin(phase)
                derivative=(np.sin(phase+2*np.pi/shape[axis])-np.sin(phase))/(.7,1.1,.9)[axis]
                expected=h.copy()
                for c in range(3):
                    b,d=(c+1)%3,(c+2)%3
                    if axis==b and field==d: expected[c]-=.04*derivative/2
                    if axis==d and field==b: expected[c]+=.04*derivative/2
                out=call(cp.asarray(e),cp.asarray(h),cp.asarray(mu),(.7,1.1,.9),.04)
                np.testing.assert_allclose(out.get(),expected,rtol=2e-12,atol=2e-12)
        e=np.ones((3,2,3,4),dtype=np.float32)
        h=np.ones_like(e); mu=np.ones_like(e)
        np.testing.assert_array_equal(call(e,h,mu,(1,1,1),.1),h)

    def test_invalid_inputs(self):
        a=np.ones((3,2,3,4),dtype=np.float32)
        with self.assertRaises(ValueError): call(a,a,a,(1,1,0),.1)
        with self.assertRaises(ValueError): call(a,a,a[:,:,:,:-1],(1,1,1),.1)
        with self.assertRaises(TypeError): call(a,a,a.astype(np.float64),(1,1,1),.1)
        with self.assertRaises(ValueError): call(a,a,a,(1,1,1),.1,implementation='invalid')

    def test_periodic_impulse_hand_calculation(self):
        import cupy as cp
        e=np.zeros((3,2,2,2),dtype=np.float64)
        h=np.zeros_like(e); mu=np.ones_like(e)
        e[2,0,0,0]=1
        arrays=[cp.asarray(x) for x in (e,h,mu)]
        out=call(*arrays,(1.,1.,1.),1.)
        expected=np.zeros_like(e)
        expected[0,0,0,0]=1; expected[0,0,1,0]=-1
        expected[1,0,0,0]=-1; expected[1,1,0,0]=1
        np.testing.assert_array_equal(out.get(),expected)
        for got,want in zip(arrays,(e,h,mu)):
            np.testing.assert_array_equal(got.get(),want)


def physical_checks():
    """Analytic checks independent of both roll and the slice-based oracle."""
    from emkernels.workloads import make_case
    from emkernels.registry.candidates import MAG

    for dtype in ('float32', 'float64'):
        # A non-multiple of the block size with nonuniform component-wise mu.
        case = make_case(MAG, (7, 11, 13), dtype, 1701)
        case.name = 'magnetic-constant-' + dtype
        case.arrays['e'].fill(2)
        yield case, case.arrays['h'].copy()
        for axis in range(3):
            shape = [7, 11, 13]
            shape[(axis + 2) % 3] = 1
            for sign in (1, -1):
                case = make_case(MAG, shape, dtype, 1702 + axis)
                case.name = f'magnetic-periodic-{axis}-{sign:+d}-{dtype}'
                field, target = (axis + sign) % 3, (axis - sign) % 3
                e = case.arrays['e']
                e.fill(0)
                # E is a unit plane at coordinate zero. Its forward difference
                # is -1 at zero and +1 at the opposite periodic face.
                np.moveaxis(e[field], axis, 0)[0] = 1
                expected = case.arrays['h'].copy()
                view = np.moveaxis(expected[target], axis, 0)
                mu = np.moveaxis(case.arrays['mu'][target], axis, 0)
                scale = sign * case.params['dt'] / case.params['spacing'][axis]
                view[0] += scale / mu[0]
                view[-1] -= scale / mu[-1]
                yield case, expected


def check_legacy_dispatch(call, arrays, params):
    """Check actual old-kernel dispatch, even when a wrong kernel gives equal values."""
    from unittest.mock import patch
    namespace = call.func.__globals__
    original = namespace['_kernel']
    calls = []

    def observe(precision, suffix=''):
        calls.append(suffix)
        return original(precision, suffix) if suffix else original(precision)

    with patch.dict(namespace, _kernel=observe):
        out = call(**arrays, **params)
    if calls != ['']:
        raise ValueError(f'cuda_b256 did not select the legacy kernel: {calls}')
    return out


class TestMagneticRoutes(unittest.TestCase):
    def test_analytic_cases(self):
        cases = list(physical_checks())
        self.assertEqual(len({case.name for case, _ in cases}), 14)
        for case, expected in cases:
            with self.subTest(case=case.name):
                result = cpu_reference(**case.arrays, **case.params)
                tol = 3e-5 if result.dtype == np.float32 else 2e-12
                np.testing.assert_allclose(result, expected, rtol=tol, atol=tol)

    def test_wrong_explicit_route_rejected(self):
        from functools import partial

        def wrong_call(**kwargs):
            return _kernel('float', '_fused')

        with self.assertRaisesRegex(ValueError, 'legacy kernel'):
            # Use a local test double to avoid compiling any kernel.
            from types import FunctionType
            wrong = FunctionType(wrong_call.__code__, {'_kernel': lambda *args: None})
            check_legacy_dispatch(partial(wrong), {}, {})
