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
