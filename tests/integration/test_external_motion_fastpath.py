"""External transforms need no image-motion cache, with unchanged tracking rules."""
import itertools
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.baselines.full_line_v1.protection import (
    ProtectedWhiteLineSegmenter as FrozenProtection)
from white_line.motion import MotionEstimate
from white_line.protection import ProtectedWhiteLineSegmenter


class ExternalMotionFastPathTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((80, 120, 3), (29, 83, 36), np.uint8)
        self.mask = np.zeros(self.frame.shape[:2], np.uint8)
        self.mask[20:40, 50:70] = 255
        self.supplied = np.array([[1., 0., 3.], [0., 1., -2.], [0., 0., 1.]])
        self.fallback = np.array([[1., 0., 7.], [0., 1., 4.], [0., 0., 1.]])

    def test_disabled_estimation_keeps_legacy_matrix_selection_without_resize(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=False)
        processor._previous_small = self.frame.copy()
        processor._previous_allowed = self.mask.copy()
        for temporal, reset, supplied, fallback in itertools.product(
                (False, True), ('', 'forced_cut'), (None, self.supplied), (None, self.fallback)):
            processor.temporal = temporal
            expected = FrozenProtection._motion(processor, self.frame, self.mask,
                                                  reset, supplied, fallback)
            with self.subTest(temporal=temporal, reset=reset,
                    supplied=supplied is not None, fallback=fallback is not None), patch(
                    'white_line.protection.cv2.resize', side_effect=AssertionError('unused resize')), patch(
                    'white_line.protection.estimate_background_motion',
                    side_effect=AssertionError('disabled estimation')):
                actual = processor._motion(self.frame, self.mask, reset, supplied, fallback)
                np.testing.assert_array_equal(actual[0], expected[0])
                self.assertIsNone(actual[1])
                self.assertIsNone(actual[2])
                for key in expected[3]:
                    if key != 'elapsed_ms':
                        self.assertEqual(actual[3][key], expected[3][key], key)

    def test_successful_external_frame_clears_old_thumbnail_state(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=True, refine_geometry=False)
        prior = {'center_midline': dict(endpoints=[[60., 15.], [60., 65.]], widths=[4., 4.])}
        processor.process_projected(self.frame, 0, 0., priors=prior, occlusion_mask=self.mask)
        self.assertIsNotNone(processor._previous_small)
        self.assertIsNotNone(processor._previous_allowed)
        processor.estimate_motion = False
        with patch('white_line.protection.estimate_background_motion',
                   side_effect=AssertionError('disabled estimation')):
            result = processor.process_projected(self.frame, 1, 33., priors=prior,
                occlusion_mask=self.mask, motion_h=self.supplied)
        self.assertEqual(result.diagnostics['protection_motion']['source'], 'supplied_independent_motion')
        self.assertIsNone(processor._previous_small)
        self.assertIsNone(processor._previous_allowed)
        # Re-enabling flow must first establish a fresh reference, never align
        # the new image against a stale thumbnail from before external mode.
        processor.estimate_motion = True
        with patch('white_line.protection.estimate_background_motion',
                   side_effect=AssertionError('no fresh reference yet')):
            processor.process_projected(self.frame, 2, 66., priors=prior, occlusion_mask=self.mask)
        self.assertIsNotNone(processor._previous_small)

    def test_estimator_enabled_supplied_frame_still_prepares_next_flow_reference(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=True, motion_max_edge=64)
        matrix, small, allowed, detail = processor._motion(
            self.frame, self.mask, '', self.supplied, self.fallback)
        self.assertIs(matrix, self.supplied)
        self.assertEqual(detail['source'], 'supplied_independent_motion')
        expected_small = cv2.resize(self.frame, (64, 43), interpolation=cv2.INTER_AREA)
        expected_allowed = cv2.resize((self.mask == 0).astype(np.uint8), (64, 43),
                                     interpolation=cv2.INTER_NEAREST)
        np.testing.assert_array_equal(small, expected_small)
        np.testing.assert_array_equal(allowed, expected_allowed)
        processor._previous_small, processor._previous_allowed = small, allowed
        estimate = MotionEstimate(np.eye(3), True, 'controlled', confidence=.8)
        with patch('white_line.protection.estimate_background_motion', return_value=estimate) as flow:
            _, _, _, detail = processor._motion(self.frame, self.mask, '', None, self.fallback)
        self.assertEqual(detail['source'], 'independent_background_lk')
        self.assertIs(flow.call_args.args[0], small)
        self.assertIs(flow.call_args.args[2], allowed)
        self.assertEqual(flow.call_count, 1)


if __name__ == '__main__':
    unittest.main()
