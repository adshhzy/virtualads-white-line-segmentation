from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import sys
import unittest

import numpy as np

from white_line.observation_preprocessing import prepare_local_observation_frame
from white_line.observations import LineGeometry
from white_line.parallel_line import observe_parallel_parents


class TorchParallelTests(unittest.TestCase):
    def test_each_chunk_returns_its_own_lines_after_graph_readback(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')

        frame = np.full((224, 330, 3), 50, np.uint8)
        priors = []
        centers = [23, 66, 102, 148, 185]
        for index, y in enumerate(centers):
            frame[y-2:y+3] = 225
            predicted_y = y + index - 2
            priors.append(LineGeometry([12, predicted_y], [315, predicted_y], 5, 5))
        # Five active priors share the pinned result buffer across 3- and 2-line graphs.
        observed = observe_parallel_parents(frame, priors, lsd_backend='torch_parallel')
        np.testing.assert_allclose([o.geometry.midpoint[1] for o in observed], centers, atol=.4)

    def test_math_keeps_fp32_with_a_different_host_default(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        from white_line._torch_parallel_fit import fit_profiles
        from white_line._torch_parallel_profiles import sample_profiles

        image = torch.full((80, 160, 3), 58, dtype=torch.uint8)
        image[37:42] = 224
        plans = torch.tensor([[8, 35, 1, 0, 135, 5, 5, 16, .14, 6, 32, .15]], dtype=torch.float32)
        counts = torch.tensor([24], dtype=torch.int64)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            scores = sample_profiles(image, None, plans, counts, 24)
            values = fit_profiles(scores, plans, counts)
        finally:
            torch.set_default_dtype(previous)
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(values.dtype, torch.float32)
        self.assertEqual(values[0, 7].item(), 0.)
        np.testing.assert_allclose(values[0, :2].numpy(), [4, 4], atol=.4)

    def test_replayed_graph_uses_current_roi_and_mask_for_each_caller(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('CUDA PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')

        def observe(args):
            width, offset, mask_mode, mask_value = args
            frame = np.full((96, width, 3), (46, 91, 51), dtype=np.uint8)
            frame[46+offset:51+offset] = 224
            mask = None
            if mask_mode:
                mask = np.full(frame.shape[:2], mask_value, dtype=type(mask_value))
                if mask_mode == 'partial':
                    mask[:, :width//3] = mask[:, 2*width//3:] = 0
            prior = LineGeometry([8, 48], [width-9, 48], 5, 5)
            ctx = prepare_local_observation_frame(frame, occlusion_mask=mask)
            observed, empty = observe_parallel_parents(frame, [prior, None], prepared=ctx, lsd_backend='torch_parallel')
            self.assertIsNone(empty)
            self.assertEqual(observed.diagnostics['lsd_backend'], 'torch_parallel')
            if mask_mode == 'blocked':
                self.assertIsNone(observed.geometry)
            else:
                self.assertIsNotNone(observed.geometry)
                self.assertLess(abs(observed.geometry.midpoint[1]-48-offset), .45)
                np.testing.assert_allclose(observed.geometry.direction, [1, 0], atol=.004)
                self.assertEqual(observed.geometry.width0, 5)

        # Exercise all single-line row buckets and mask-to-unmasked transitions.
        # Small fractions and wide integers must survive staging as nonzero.
        tasks = [(240, 3, 'partial', np.uint8(255)), (450, -2, 'partial', True),
                 (590, 2, 'blocked', np.int16(-256)), (590, 2, None, None),
                 (732, -4, 'blocked', np.float32(.25)), (732, -4, None, None)]
        with patch.dict(sys.modules, {'white_line._cuda_parallel': None, 'white_line._cuda_lsd': None}):
            for task in tasks:
                observe(task)
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(observe, tasks))
