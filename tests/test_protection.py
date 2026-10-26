import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.protection import (ProtectedWhiteLineSegmenter, protection_alpha,
                                   regions_from_priors)
from white_line.observations import LineGeometry
from white_line.motion import MotionEstimate
from white_line.baselines.calibrated_v1.calibrated_pipeline import CalibratedWhiteLineSegmenter as Frozen


def image():
    frame = np.full((200, 300, 3), (25, 80, 30), np.uint8)
    cv2.line(frame, (150, 30), (150, 170), (215, 220, 215), 4)
    return frame


def priors(x=150., width=4.):
    return {'center_midline': dict(endpoints=[[x, 30.], [x, 170.]], widths=[width, width])}


class ProtectionTests(unittest.TestCase):
    def test_frozen_source_integrity(self):
        folder = Path(__file__).resolve().parents[1] / 'white_line/baselines/calibrated_v1'
        snapshot = json.loads((folder / 'SNAPSHOT.json').read_text())
        for name, digest in snapshot['files'].items():
            self.assertEqual(hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest)

    def test_continuous_core_and_only_outer_feather(self):
        geometry = LineGeometry([20, 10], [20, 90], 2, 2)
        alpha = protection_alpha((100, 50), geometry)
        self.assertEqual(alpha.dtype, np.float32)
        np.testing.assert_array_equal(alpha[10:91, 19:22], 1.)
        self.assertEqual(alpha[50, 10], 0.)
        self.assertTrue(np.any((alpha > 0) & (alpha < 1)))
        self.assertEqual(alpha[5, 20], 0.)
        self.assertEqual(alpha[95, 20], 0.)

    def test_blank_missing_paint_and_occlusion_do_not_punch_protection(self):
        frame = image()
        frame[65:100] = (25, 80, 30)
        occlusion = np.zeros(frame.shape[:2], np.uint8)
        occlusion[110:130, 145:155] = 1
        processor = ProtectedWhiteLineSegmenter(estimate_motion=False, refine_geometry=False)
        result = processor.process_projected(frame, 0, 0., priors=priors(), occlusion_mask=occlusion)
        alpha = result.compose_protection_alpha()
        np.testing.assert_array_equal(alpha[30:171, 150], 1.)
        visible = result.compose_full_frame_mask()
        self.assertEqual(int(visible[65:100].sum()), 0)
        self.assertEqual(int(visible[110:130, 145:155].sum()), 0)
        blank = processor.process_projected(np.zeros_like(frame), 1, 33., priors=priors(), motion_h=np.eye(3))
        self.assertGreater(blank.compose_protection_alpha().sum(), 0)
        self.assertEqual(blank.compose_full_frame_mask().sum(), 0)

    def test_pale_soil_outside_band_not_protected_and_no_white_is_drawn(self):
        frame = image(); frame[80:130, 200:230] = 220
        result = ProtectedWhiteLineSegmenter(refine_geometry=False).process_projected(
            frame, 0, 0., priors=priors())
        self.assertEqual(result.compose_protection_alpha()[80:130, 200:230].sum(), 0.)
        self.assertEqual(frame[100, 210, 0], 220)

    def test_projected_jitter_smoothed_against_independent_motion(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=False, refine_geometry=False)
        raw, stable = [], []
        for index in range(16):
            result = processor.process_projected(image(), index, index * 33.,
                priors=priors(150 + (-1) ** index * 2), motion_h=np.eye(3))
            region = result.regions[0]
            raw.append(region.raw_protection_geometry.midpoint[0])
            stable.append(region.protection_geometry.midpoint[0])
        self.assertLess(np.std(stable[4:]), np.std(raw[4:]) * .4)

    def test_pan_is_compensated_not_smoothed_into_trailing_line(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=False, refine_geometry=False)
        processor.process_projected(image(), 0, 0., priors=priors())
        motion = np.array([[1, 0, 20], [0, 1, 0], [0, 0, 1.]])
        result = processor.process_projected(image(), 1, 33., priors=priors(170), motion_h=motion)
        self.assertAlmostEqual(result.regions[0].protection_geometry.midpoint[0], 170.)

    def test_no_motion_does_not_reuse_unaligned_history(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=False, refine_geometry=False)
        processor.process_projected(image(), 0, 0., priors=priors())
        result = processor.process_projected(image(), 1, 33., priors=priors(160))
        self.assertFalse(result.regions[0].diagnostics['protection']['history_used'])
        self.assertEqual(result.regions[0].protection_geometry.midpoint[0], 160)

    def test_cut_gap_scene_and_low_calibration_clear_history(self):
        for kwargs, timestamp in [({'force_cut': True}, 33.), ({'scene_id': 'next'}, 33.), ({}, 500.)]:
            processor = ProtectedWhiteLineSegmenter(estimate_motion=False, refine_geometry=False)
            processor.process_projected(image(), 0, 0., priors=priors())
            result = processor.process_projected(image(), 1, timestamp, priors=priors(160),
                motion_h=np.eye(3), **kwargs)
            self.assertFalse(result.regions[0].diagnostics['protection']['history_used'])
        result = processor.process_projected(image(), 2, 600., priors=priors(), calibration_confidence=0)
        self.assertEqual(result.compose_protection_alpha().sum(), 0)
        self.assertFalse(processor._history)

    def test_finite_endpoints_are_not_roi_edges(self):
        result = ProtectedWhiteLineSegmenter(refine_geometry=False).process_projected(
            image(), 0, 0., priors=priors())
        alpha = result.compose_protection_alpha()
        self.assertEqual(alpha[:27].sum(), 0.)
        self.assertEqual(alpha[174:].sum(), 0.)
        self.assertEqual(alpha[:, :146].sum(), 0.)

    def test_dynamic_crop_identity_and_output_ownership(self):
        processor = ProtectedWhiteLineSegmenter(refine_geometry=False, estimate_motion=False)
        first = processor.process_projected(image(), 0, 0., priors=priors(25))
        self.assertEqual(len(first.regions), 3)
        before = first.regions[0].protection_alpha.copy()
        second = processor.process_projected(image(), 1, 33., priors=priors(50),
            motion_h=np.array([[1, 0, 25], [0, 1, 0], [0, 0, 1.]]))
        self.assertNotEqual(first.regions[0].bbox, second.regions[0].bbox)
        np.testing.assert_array_equal(first.regions[0].protection_alpha, before)
        second.regions[0].protection_geometry.p0[:] = -999
        self.assertGreater(processor._history['center_midline'].p0[0], 0)
        second.regions[0].geometry.p0[:] = -999
        self.assertGreater(processor._direct_history['center_midline']['geometry'].p0[0], 0)
        union = second.compose_protection_alpha(); union[:] = 0
        self.assertGreater(second.regions[0].protection_alpha.sum(), 0)

    def test_bad_input_does_not_consume_frame(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=False)
        processor.process_projected(image(), 0, 0., priors=priors())
        with self.assertRaises(ValueError):
            processor.process_projected(image(), 1, 33., priors=priors(), motion_h=np.zeros((3, 3)))
        processor.process_projected(image(), 1, 33., priors=priors(), motion_h=np.eye(3))
        with self.assertRaises(ValueError):
            processor.process_projected(image(), 1, 34., priors=priors())

    def test_calibrated_visible_arrays_exactly_preserve_frozen_pipeline(self):
        old, new = Frozen(), ProtectedWhiteLineSegmenter(estimate_motion=False)
        h = np.array([[4, 0, 150], [0, 8, 100], [0, 0, 1.]])
        for index in range(3):
            arguments = dict(frame_id=index, timestamp_ms=index * 33., world_to_image=h)
            a = old.process(image(), **arguments)
            b = new.process(image(), **arguments)
            for ar, br in zip(a.regions, b.regions):
                self.assertEqual(ar.bbox, br.bbox)
                for field in ('visible_mask', 'visible_confidence', 'geometry_band'):
                    np.testing.assert_array_equal(getattr(ar, field), getattr(br, field))

    def test_downstream_failure_rolls_back_calibrated_state(self):
        processor = ProtectedWhiteLineSegmenter(estimate_motion=False)
        h = np.array([[4, 0, 150], [0, 8, 100], [0, 0, 1.]])
        processor.process(image(), 0, 0., world_to_image=h)
        with patch.object(processor, '_protect', side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError): processor.process(image(), 1, 33., world_to_image=h)
        processor.process(image(), 1, 33., world_to_image=h)

    def test_invalid_and_offscreen_priors(self):
        with self.assertRaises(ValueError): regions_from_priors((200, 300), priors(width=-1))
        with self.assertRaises(ValueError): regions_from_priors((200, 300), {'unknown': priors()['center_midline']})
        result = ProtectedWhiteLineSegmenter().process_projected(image(), 0, 0., priors=priors(-1000))
        self.assertIsNone(result.regions[0].protection_alpha)
        self.assertEqual(result.compose_protection_alpha().sum(), 0)

    def test_larger_image_uses_bounded_thumbnail(self):
        processor = ProtectedWhiteLineSegmenter(refine_geometry=False, estimate_motion=False)
        frame = np.full((1080, 1920, 3), 45, np.uint8)
        processor.process_projected(frame, 0, 0., priors=priors())
        self.assertLessEqual(max(processor._previous_small.shape[:2]), 480)

    def test_padding_cannot_silently_crop_protection_edges(self):
        with self.assertRaisesRegex(ValueError, 'padding'):
            ProtectedWhiteLineSegmenter(padding=(0, 0))
        result = ProtectedWhiteLineSegmenter(refine_geometry=False).process_projected(
            image(), 0, 0., priors=priors())
        expected = protection_alpha(image().shape[:2], result.regions[0].protection_geometry)
        np.testing.assert_array_equal(result.compose_protection_alpha(), expected)

    def test_motion_quality_is_not_replaced_by_calibration_quality(self):
        processor = ProtectedWhiteLineSegmenter(refine_geometry=False)
        processor.process_projected(image(), 0, 0., priors=priors())
        estimate = MotionEstimate(np.eye(3), True, 'test', confidence=.3)
        with patch('white_line.protection.estimate_background_motion', return_value=estimate):
            result = processor.process_projected(image(), 1, 33., priors=priors())
        temporal = result.regions[0].diagnostics['temporal']
        self.assertLessEqual(temporal['history_weight'], np.exp(-33 / 90) * .3 + 1e-7)

    def test_thumbnail_motion_preserves_opencv_pixel_centres(self):
        processor = ProtectedWhiteLineSegmenter(refine_geometry=False)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        processor.process_projected(frame, 0, 0., priors=priors())
        motion = np.array([[1.05, -.03, 2], [.03, 1.05, -1], [0, 0, 1.]])
        estimate = MotionEstimate(motion, True, 'test', confidence=.9)
        with patch('white_line.protection.estimate_background_motion', return_value=estimate):
            observed, _, _, _ = processor._motion(frame, None, '', None, None)
        resize = np.array([[.25, 0, -.375], [0, .25, -.375], [0, 0, 1.]])
        np.testing.assert_allclose(observed, np.linalg.inv(resize) @ motion @ resize)


if __name__ == '__main__': unittest.main()
