"""Exact coordinates and detector inputs for allocation-saving LSD paths."""
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.block_lsd import _lsd_edges, _tile_maps


class BlockMapOptimizationTests(unittest.TestCase):
    def test_maps_keep_original_rounding_for_rotated_reversed_and_tail_tiles(self):
        rng = np.random.default_rng(929)
        image = rng.integers(0, 256, (180, 320), dtype=np.uint8)
        # Fractional tails remain independently sampled; offscreen origins
        # exercise cancellation and reversed endpoints change both vectors.
        cases = [
            ([20., 90.], [300., 90.], 0., 160., 25),
            ([19.375, 7.09375], [301.78125, 165.53125], 136., 296., 24),
            ([301.78125, 165.53125], [19.375, 7.09375], 123.714891, 283.714891, 31),
            ([-5000.1321, 91.273], [6000.712, 104.231], 5017.32597, 5177.32597, 24),
            ([70.625, -100.3125], [85.0625, 310.71875], 280.433172, 327.99318, 29),
            ([101.03125, 158.21875], [98.84375, 20.53125], 0., 71.7211, 22),
        ]
        for p0, p1, begin, end, radius in cases:
            with self.subTest(p0=p0, p1=p1, begin=begin):
                p0, p1 = np.array(p0, np.float64), np.array(p1, np.float64)
                direction = (p1 - p0) / np.linalg.norm(p1 - p0)
                normal = np.array([-direction[1], direction[0]])
                along = np.arange(begin, end + .001, dtype=np.float32)
                normal_values = np.arange(-radius, radius + 1, dtype=np.float32)
                original = (p0 + along[None, :, None] * direction
                            + normal_values[:, None, None] * normal)
                expected = original[..., 0].astype(np.float32), original[..., 1].astype(np.float32)
                actual = _tile_maps(p0, direction, normal_values[:, None] * normal, along)
                for before, after in zip(expected, actual):
                    self.assertEqual(after.dtype, np.float32)
                    self.assertTrue(after.flags.c_contiguous)
                    self.assertEqual(before.tobytes(), after.tobytes())
                before_pixels = cv2.remap(image, *expected, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT)
                after_pixels = cv2.remap(image, *actual, cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT)
                np.testing.assert_array_equal(before_pixels, after_pixels)

    def test_normalization_preserves_detector_bytes_and_skips_unused_median(self):
        rng = np.random.default_rng(117)
        for dtype in (np.uint8, np.float32):
            for has_invalid in (False, True):
                with self.subTest(dtype=dtype, has_invalid=has_invalid):
                    # Strided inputs exercise copy=False without assuming
                    # contiguous source data or mutating caller intensities.
                    gray = rng.integers(0, 256, (51, 322), dtype=np.uint8).astype(dtype)[:, ::2]
                    valid = np.ones(gray.shape, np.float32)
                    if has_invalid:
                        valid[:7, 20:80] = 0
                        valid[-3:, :] = 0
                    snapshot = gray.copy()
                    values = gray[valid != 0]
                    low, high = np.percentile(values, [5., 98.])
                    gain = min(12., 220. / max(float(high - low), 1.))
                    expected = np.clip((gray.astype(np.float32) - low) * gain + 15., 0, 255)
                    expected[valid == 0] = float(np.median(values) - low) * gain + 15.
                    expected = np.clip(expected, 0, 255).astype(np.uint8)

                    class CaptureDetector:
                        def detect(self, enhanced):
                            self.enhanced = enhanced.copy()
                            return None, None, None, None

                    detector = CaptureDetector()
                    with patch('white_line.block_lsd.np.median', wraps=np.median) as median:
                        result = _lsd_edges(gray, valid, detector,
                            angle_tangent=math.tan(math.radians(8.)), min_length=18.,
                            min_edge_contrast=3., sample_spacing=8.)
                    np.testing.assert_array_equal(detector.enhanced, expected)
                    np.testing.assert_array_equal(gray, snapshot)
                    self.assertEqual(median.call_count, int(has_invalid))
                    self.assertEqual(result[-1], 'no_lsd_segments')


if __name__ == '__main__':
    unittest.main()
