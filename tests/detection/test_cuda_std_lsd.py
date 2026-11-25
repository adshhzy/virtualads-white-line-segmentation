import unittest

import cv2
import numpy as np


class CudaStdLsdTests(unittest.TestCase):
    def test_ordered_lines_and_widths_match_opencv_on_real_cuda(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('CUDA PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        from white_line._cuda_lsd import get_detector

        cpu = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        gpu = get_detector()
        optimized = get_detector(optimized=True)
        rng = np.random.default_rng(215)
        images = [np.zeros((49, 161), np.uint8)]
        for shape in ((49, 161), (40, 160), (80, 128), (128, 160)):
            for i in range(5):
                image = rng.integers(0, 256, shape, dtype=np.uint8)
                if i % 2:
                    cv2.line(image, (1, 12), (shape[1]-2, 14), 235, 3)
                images.append(image)
        with torch.inference_mode():
            batch = gpu.detect_many(images)
            fast_batch = optimized.detect_many(images)
        for image, observed, fast in zip(images, batch, fast_batch):
            truth = cpu.detect(image)
            single = gpu.detect(image)
            for expected, batched, separate, optimized_output in zip(truth, observed, single, fast):
                if expected is None:
                    self.assertIsNone(batched)
                    self.assertIsNone(separate)
                    self.assertIsNone(optimized_output)
                else:
                    np.testing.assert_allclose(batched, expected, rtol=0., atol=1e-5)
                    np.testing.assert_array_equal(batched, separate)
                    self.assertEqual(optimized_output.shape, batched.shape)
                    self.assertEqual(optimized_output.dtype, batched.dtype)
                    self.assertEqual(optimized_output.tobytes(), batched.tobytes())

        for detector in (gpu, optimized):
            with detector.profile_batches() as profile:
                instrumented = detector.detect_many([images[1], images[-1]])
            self.assertEqual(len(profile), 2)
            for record in profile:
                self.assertGreater(record['gpu_kernel_ms'], 0.)
                self.assertGreater(record['growth_calls'], 0)
                self.assertGreater(record['kernel_phase_ms']['region_grow'], 0.)
            for before, after in zip((batch[1], batch[-1]), instrumented):
                for stable, measured in zip(before, after):
                    if stable is None:
                        self.assertIsNone(measured)
                    else:
                        self.assertEqual(stable.tobytes(), measured.tobytes())
