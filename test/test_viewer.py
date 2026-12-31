"""Viewer consumes field snapshots, not interpolated animation frames."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples import visualize


class ViewerTest(unittest.TestCase):
    def test_shapes_and_source(self):
        data = visualize.collect('numpy')
        self.assertEqual(data['line'].shape, (96, 65))
        self.assertEqual(data['volume'].shape, (32, 17, 19, 23))
        self.assertEqual(data['spectrum'].shape, (96, 2, 33))
        self.assertEqual(np.flatnonzero(data['line'][0]).tolist(), [32])
        self.assertEqual(np.argwhere(data['volume'][0]).tolist(), [[8, 9, 11]])

    def test_export(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / 'view.html'
            visualize.export(target, 'numpy')
            html = target.read_text(encoding='utf-8')
            self.assertNotIn('/*FIELDS*/', html)
            self.assertIn('"verified":false', html)
            with self.assertRaises(FileExistsError):
                visualize.export(target, 'numpy')
