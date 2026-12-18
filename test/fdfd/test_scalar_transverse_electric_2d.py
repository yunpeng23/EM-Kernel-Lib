import unittest

import numpy as np

from ... import fdfd, get_operator, list_implementations, list_operators

NAME = 'fdfd.scalar_transverse_electric_2d'


def cpu_reference(a, p):
    u, sigma, epsilon = a['u'], a['sigma'], a['epsilon']
    nx, nz = u.shape
    dx, dz = p['spacing']
    omega, mu = p['omega'], p['mu']
    out = np.empty_like(u)
    for i in range(nx):
        for k in range(nz):
            lap = (u[(i + 1) % nx, k] - 2 * u[i, k] + u[(i - 1) % nx, k]) / dx**2
            lap += (u[i, (k + 1) % nz] - 2 * u[i, k] + u[i, (k - 1) % nz]) / dz**2
            out[i, k] = -lap + (1j * omega * mu * sigma[i, k] - omega**2 * mu * epsilon[i, k]) * u[i, k]
    return out


class ScalarTransverseElectricTests(unittest.TestCase):
    def test_registered_calls(self):
        self.assertIn(NAME, list_operators('fdfd'))
        params = dict(spacing=(0.7, 1.3), omega=0.8, mu=1.2)
        for shape in [(1, 1), (2, 7), (9, 5)]:
            for dtype, tol in [(np.complex64, 3e-5), (np.complex128, 2e-12)]:
                rng = np.random.default_rng(719)
                u = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
                arrays = dict(u=u, sigma=np.full(shape, 0.25, u.real.dtype),
                              epsilon=np.ones(shape, u.real.dtype))
                expected = cpu_reference(arrays, params)
                for key in list_implementations(NAME, 'numpy'):
                    fn = get_operator(NAME, 'numpy', key)
                    out = fn(**arrays, **params)
                    self.assertEqual(out.dtype, dtype)
                    self.assertFalse(np.shares_memory(out, u))
                    np.testing.assert_allclose(out, expected, atol=tol, rtol=tol)

    def test_public_interface(self):
        u = np.ones((2, 3), np.complex64)
        call = fdfd.scalar_transverse_electric_2d
        result = call(u, np.zeros_like(u.real), np.ones_like(u.real), (1, 1), 1, 1)
        np.testing.assert_array_equal(result, -u)
        with self.assertRaises(ValueError):
            get_operator(NAME, 'numpy', 'cuda_b64')
        with self.assertRaises(ValueError):
            get_operator('fdfd.unknown')
