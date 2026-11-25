import math
import unittest

import numpy as np

from white_line.observations import LineGeometry
from white_line.observation_preprocessing import prepare_local_observation_frame
from white_line.parallel_line import observe_parallel_parents


class CudaParallelTests(unittest.TestCase):
    def test_sloped_position_with_occlusion_and_unsupported_line(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('CUDA PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        y, x = np.indices((180, 352))
        offset = 3. + .018*(x-24)
        paint = np.clip(3. - np.abs(y-75-offset), 0., 1.)
        bgr = np.uint8(np.array([46, 91, 51]) + paint[..., None]*145)
        bgr[55:100, 130:220] = [188, 193, 196]
        occlusion = np.zeros(bgr.shape[:2], bool)
        occlusion[54:101, 129:221] = True
        prior = LineGeometry([24, 75], [327, 75], 5., 5.)
        background = LineGeometry([24, 142], [327, 142], 5., 5.)
        context = prepare_local_observation_frame(bgr, occlusion_mask=occlusion)
        with torch.inference_mode():
            observed, missing, empty = observe_parallel_parents(bgr, [prior, background, None], prepared=context)
        self.assertIsNone(empty)
        self.assertIsNone(missing.geometry)
        self.assertIsNotNone(observed.geometry)
        self.assertGreater(observed.confidence, .15)
        self.assertAlmostEqual(observed.geometry.midpoint[1], 78+.018*303/2, delta=.75)
        np.testing.assert_allclose(observed.geometry.direction, [math.cos(math.atan(.018)), math.sin(math.atan(.018))],
                                   atol=.004)
        self.assertEqual((observed.geometry.width0, observed.geometry.width1), (5., 5.))
        self.assertEqual(observed.width_samples, [])
        context = prepare_local_observation_frame(bgr, occlusion_mask=np.ones(bgr.shape[:2], bool))
        blocked, = observe_parallel_parents(bgr, [prior], prepared=context)
        self.assertIsNone(blocked.geometry)
