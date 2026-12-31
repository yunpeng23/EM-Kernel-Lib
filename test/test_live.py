"""Exercise the live solver without starting the HTTP server."""
import os
import unittest

import numpy as np

from examples import live, visualize


class LiveTest(unittest.TestCase):
    def verify(self, backend):
        reference = visualize.collect(backend)
        sim = live.Simulation(backend)
        for mode in ('line', 'volume'):
            session = sim.reset(mode, 1., 32, 1., 2.)['id']
            for i, field in enumerate(reference[mode]):
                result = np.frombuffer(sim.advance(session, i, 0), dtype='<f8')
                expected = field.ravel()
                if mode == 'line':
                    expected = np.concatenate([expected, reference['spectrum'][i].ravel()])
                np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)
            sim.advance(session, sim.step, 0)

    def test_numpy(self):
        self.verify('numpy')

    @unittest.skipUnless(os.getenv('EM_KERNEL_TEST_CUDA') == '1', 'requires CUDA')
    def test_cuda(self):
        self.verify('cuda')

    def test_controls(self):
        sim = live.Simulation('numpy')
        first = sim.reset('line', 0., 20, 0., 2.)['id']
        self.assertFalse(np.frombuffer(sim.advance(first, 0, 0)).any())
        self.assertEqual(np.frombuffer(sim.advance(first, 1, 2))[20], 2.)
        with self.assertRaises(ValueError):
            sim.advance(first, 1, 2)
        sim.reset('volume', 1., 20, 0., 3.)
        with self.assertRaises(ValueError):
            sim.advance(first, 2, 0)
        with self.assertRaises(ValueError):
            sim.reset('line', np.nan, 20, 0., 3.)
