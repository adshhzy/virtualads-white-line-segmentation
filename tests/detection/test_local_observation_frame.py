"""Local preprocessing preserves the eager interpolation and mask contract."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.observation_preprocessing import (
    LocalObservationFrame, prepare_local_observation_frame,
    prepare_observation_frame, resolve_observation_frame, sample_observation_tile)


class LocalObservationFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def assert_same_samples(self, frame, mask, mx, my):
        eager = prepare_observation_frame(frame, occlusion_mask=mask)
        local = prepare_local_observation_frame(frame, occlusion_mask=mask)
        reference = sample_observation_tile(eager, mx, my)
        actual = sample_observation_tile(local, mx, my)
        for old, new in zip(reference, actual):
            self.assertEqual(new.dtype, np.float32)
            self.assertEqual(new.tobytes(), old.tobytes())
            self.assertFalse(np.shares_memory(new, frame))
            if mask is not None:
                self.assertFalse(np.shares_memory(new, mask))

    def test_fractional_rotated_border_and_reversed_maps_are_exact(self):
        rng = np.random.default_rng(7114)
        frame = rng.integers(0, 256, (187, 331, 3), dtype=np.uint8)
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[10:85, 30:95] = 255
        mask[160:, 310:] = 1
        along, normal = np.meshgrid(np.arange(161, dtype=np.float32),
                                   np.arange(-25, 26, dtype=np.float32))
        for origin, theta in (((25.123, 90.87), .1), ((310.789, 150.12), 3.04),
                              ((-50.4, 12.01), .7), ((210.23, 175.98), -.5),
                              ((2000., 4000.), .3), ((-4000., -5000.), .7)):
            mx = (origin[0] + along * np.cos(theta) - normal * np.sin(theta)).astype(np.float32)
            my = (origin[1] + along * np.sin(theta) + normal * np.cos(theta)).astype(np.float32)
            for occlusion in (None, mask, mask.astype(bool), mask.astype(np.float64) / 255.):
                with self.subTest(origin=origin, theta=theta, mask=occlusion is not None):
                    self.assert_same_samples(frame, occlusion, mx, my)

    def test_half_interpolation_grid_boundaries_keep_absolute_rounding(self):
        rng = np.random.default_rng(1142)
        frame = rng.integers(0, 256, (12, 2049, 3), dtype=np.uint8)
        # Exercise half-grid ties and adjacent floats at a large source offset.
        # The crop must retain the same float-map kernel as the full image;
        # switching to fixed-point convertMaps changes IPP interpolation.
        x = np.array([1024. + i / 32. + 1 / 64. for i in range(32)], np.float32)
        x = np.concatenate([np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)])
        mx = np.tile(x, (5, 1))
        my = np.broadcast_to(np.array([-.01, 0., 2.015625, 10.999, 11.01], np.float32)[:, None], mx.shape).copy()
        self.assert_same_samples(frame, np.zeros(frame.shape[:2], np.uint8), mx, my)

    def test_full_hd_and_strided_inputs_retain_pixel_and_mask_results(self):
        rng = np.random.default_rng(627)
        frame = rng.integers(0, 256, (1080, 3840, 3), dtype=np.uint8)[:, ::2]
        mask = rng.integers(0, 2, (1080, 3840), dtype=np.uint8)[:, ::2]
        along, normal = np.meshgrid(np.arange(161, dtype=np.float32),
                                   np.arange(-25, 26, dtype=np.float32))
        mx = (1500.123 + along * .8417 - normal * .5399).astype(np.float32)
        my = (780.875 + along * .5399 + normal * .8417).astype(np.float32)
        self.assert_same_samples(frame, mask, mx, my)

    def test_saturated_far_coordinates_cannot_wrap_into_source_crop(self):
        rng = np.random.default_rng(997)
        frame = rng.integers(0, 256, (20, 24001, 3), dtype=np.uint8)
        mx = np.array([[-1e9, -1e5, 23000.25, 23001.75, 1e5, 1e9]], np.float32)
        my = np.full_like(mx, 9.25)
        self.assert_same_samples(frame, None, mx, my)

    def test_local_prepare_borrows_inputs_without_full_frame_conversion(self):
        frame = np.full((1080, 1920, 3), 71, np.uint8)
        mask = np.zeros(frame.shape[:2], np.uint8)
        with patch('white_line.observation_preprocessing.cv2.cvtColor',
                   side_effect=AssertionError('full-frame conversion')):
            prepared = prepare_local_observation_frame(frame, occlusion_mask=mask)
        self.assertIs(prepared.source_frame, frame)
        self.assertIs(prepared.occlusion_mask, mask)
        mx, my = np.meshgrid(np.arange(100, 120, dtype=np.float32),
                             np.arange(300, 310, dtype=np.float32))
        original = frame.copy()
        real = cv2.cvtColor
        with patch('white_line.observation_preprocessing.cv2.cvtColor', wraps=real) as convert:
            tile, valid = sample_observation_tile(prepared, mx, my)
        self.assertEqual(convert.call_args.args[0].shape, (11, 21, 3))
        np.testing.assert_array_equal(frame, original)
        self.assertTrue(np.all(tile == 71))
        self.assertTrue(np.all(valid == 1))

    def test_validation_and_source_identity_are_retained(self):
        frame = np.zeros((15, 25, 3), np.uint8)
        for mask in (np.zeros((15, 24), np.uint8), np.full((15, 25), np.nan),
                     np.zeros((15, 25), np.complex64)):
            with self.assertRaisesRegex(ValueError, 'occlusion_mask'):
                prepare_local_observation_frame(frame, occlusion_mask=mask)
        prepared = prepare_local_observation_frame(frame)
        self.assertIs(resolve_observation_frame(frame, prepared, allow_local=True), prepared)
        with self.assertRaisesRegex(ValueError, 'does not support local'):
            resolve_observation_frame(frame, prepared)
        with self.assertRaisesRegex(ValueError, 'exact frame'):
            resolve_observation_frame(frame.copy(), prepared, allow_local=True)
        with self.assertRaisesRegex(ValueError, 'combined'):
            resolve_observation_frame(frame, prepared, gray_image=np.zeros((15, 25), np.uint8))
        with self.assertRaises(TypeError):
            LocalObservationFrame()


if __name__ == '__main__':
    unittest.main()
