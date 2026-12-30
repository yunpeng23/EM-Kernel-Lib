"""Cross-operator identities for the periodic Yee grid."""
import os
import unittest

import numpy as np

from emkernels.registry import get_operator


class CurlPair(unittest.TestCase):
    def check_pair(self, backend):
        if backend == 'cuda':
            import cupy as xp
        else:
            xp = np
        forward = get_operator('fdtd.yee_curl_forward_3d', backend)
        backward = get_operator('fdtd.yee_curl_backward_3d', backend)
        divergence = get_operator('fdtd.yee_magnetic_flux_divergence_3d', backend)
        rng = np.random.default_rng(301)
        spacing = (0.73, 1.21, 1.8)
        for shape in ((3, 1, 2, 5), (3, 17, 19, 23), (3, 6, 7, 129)):
            e, h = (xp.asarray(rng.standard_normal(shape)) for _ in range(2))
            ce, ch = forward(e, spacing), backward(h, spacing)
            # Periodic summation by parts gives curl_plus^T = curl_minus.
            xp.testing.assert_allclose(xp.vdot(ce, h), xp.vdot(e, ch), atol=1e-11, rtol=1e-12)
            xp.testing.assert_allclose(divergence(ce, xp.ones_like(ce), spacing), 0., atol=1e-12)
            for curl, shift in ((forward, -1), (backward, 1)):
                gradient = xp.stack([(xp.roll(h[0], shift, a) - h[0]) / dx
                                     for a, dx in enumerate(spacing)])
                xp.testing.assert_allclose(curl(gradient, spacing), 0., atol=1e-12)

    def test_cpu(self):
        self.check_pair('numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires NVIDIA')
    def test_cuda(self):
        self.check_pair('cuda')
