"""Contracts for projected finite targets, dynamic crop histories and visibility."""
from unittest import TestCase, main
from unittest.mock import patch

import cv2
import numpy as np

from white_line.calibrated_pipeline import CalibratedWhiteLineSegmenter, _refine_finite_line
from white_line.observations import LineGeometry
from white_line.projected_regions import REGION_IDS, project_regions


SHAPE = (360, 720)
H = np.array([[6., 0., 360.], [0., 6., 180.], [0., 0., 1.]])


def field(h=H, offset=0., all_line=True):
    image = np.full((*SHAPE, 3), (48, 92, 48), np.uint8)
    for region in project_regions(SHAPE, h):
        if region.bbox is None:
            continue
        p, q = region.endpoints.copy()
        normal = np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p)
        p += offset * normal
        q += offset * normal
        if all_line:
            direction = (q - p) / np.linalg.norm(q - p)
            p -= direction * 150
            q += direction * 150
        cv2.line(image, tuple(np.rint(p * 16).astype(int)), tuple(np.rint(q * 16).astype(int)),
                 (220, 220, 220), 3, cv2.LINE_AA, 4)
    return image


class CalibratedPipelineTests(TestCase):
    def test_three_regions_are_finite_and_compose_into_full_frame(self):
        frame = field()
        untouched = frame.copy()
        result = CalibratedWhiteLineSegmenter().process(frame, 0, 0., world_to_image=H)
        self.assertEqual([item.region_id for item in result.regions], list(REGION_IDS))
        combined = result.compose_full_frame_mask()
        self.assertEqual(combined.shape, SHAPE)
        for item in result.regions:
            self.assertEqual(item.status, 'visible')
            x0, y0, x1, y1 = item.bbox
            self.assertEqual(item.visible_mask.shape, (y1-y0, x1-x0))
            self.assertFalse(np.any(item.visible_mask[item.target_extent == 0]))
            self.assertFalse(np.any(item.visible_confidence[item.target_extent == 0]))
            np.testing.assert_array_equal(combined[y0:y1, x0:x1], item.visible_mask)
            # Context includes actual line pixels that correctly remain outside
            # this finite business target, even though the original line continues.
            self.assertTrue(np.any((frame[y0:y1, x0:x1, 0] > 180) & (item.target_extent == 0)))
        np.testing.assert_array_equal(frame, untouched)
        with self.assertRaises(ValueError):
            result.compose_full_frame_mask((1080, 1920))

    def test_geometry_band_is_not_a_hard_pixel_clip(self):
        result = CalibratedWhiteLineSegmenter(refine_geometry=False).process(
            field(offset=3.), 0, 0., world_to_image=H)
        self.assertTrue(any(np.any((r.visible_mask != 0) & (r.geometry_band == 0)) for r in result.regions))

    def test_failed_global_refinement_does_not_clear_current_evidence(self):
        with patch('white_line.calibrated_pipeline._refine_finite_line',
                   return_value=(None, dict(reason='weak_local_geometry', support=0., confidence=0.))):
            result = CalibratedWhiteLineSegmenter().process(field(), 0, 0., world_to_image=H)
        self.assertTrue(all(r.status == 'visible' for r in result.regions))

    def test_blank_current_image_cannot_inherit_paint(self):
        pipeline = CalibratedWhiteLineSegmenter()
        pipeline.process(field(), 0, 0., world_to_image=H)
        result = pipeline.process(np.full((*SHAPE, 3), 70, np.uint8), 1, 40., world_to_image=H)
        self.assertEqual(np.count_nonzero(result.compose_full_frame_mask()), 0)

    def test_occlusion_removes_current_pixels_and_confidence(self):
        pipeline = CalibratedWhiteLineSegmenter()
        pipeline.process(field(), 0, 0., world_to_image=H)
        blocked = np.zeros(SHAPE, np.uint8)
        blocked[165:195, :] = 255
        result = pipeline.process(field(), 1, 40., world_to_image=H, occlusion_mask=blocked)
        self.assertEqual(np.count_nonzero(result.compose_full_frame_mask()[165:195]), 0)
        for region in result.regions:
            x0, y0, x1, y1 = region.bbox
            self.assertFalse(np.any(region.visible_confidence[blocked[y0:y1, x0:x1] != 0]))
            self.assertGreater(np.count_nonzero(region.visible_mask), 0)

    def test_dynamic_crops_use_shared_calibration_motion(self):
        pipeline = CalibratedWhiteLineSegmenter()
        first = pipeline.process(field(), 0, 0., world_to_image=H)
        motion = np.array([[1.06, 0., -10.], [0., 1.04, -5.], [0., 0., 1.]])
        second_h = motion @ H
        second = pipeline.process(field(second_h), 1, 40., world_to_image=second_h)
        self.assertEqual(second.diagnostics['reset_reason'], '')
        self.assertNotEqual(first.regions[0].bbox, second.regions[0].bbox)
        self.assertNotEqual(first.regions[0].visible_mask.shape, second.regions[0].visible_mask.shape)
        self.assertTrue(all(r.diagnostics['temporal']['history_used'] for r in second.regions))
        matrix = np.asarray(second.diagnostics['motion_h'])
        np.testing.assert_allclose(matrix/matrix[2, 2], motion)

    def test_offscreen_identity_does_not_reuse_another_regions_history(self):
        pipeline = CalibratedWhiteLineSegmenter()
        pipeline.process(field(), 0, 0., world_to_image=H)
        moved = H.copy()
        moved[0, 2] += 1000.
        absent = pipeline.process(field(moved), 1, 40., world_to_image=moved)
        self.assertEqual([r.region_id for r in absent.regions], list(REGION_IDS))
        self.assertTrue(all(r.status == 'out_of_frame' and r.bbox is None for r in absent.regions))
        returned = pipeline.process(field(), 2, 80., world_to_image=H)
        self.assertFalse(any(r.diagnostics['temporal']['history_used'] for r in returned.regions))

    def test_scene_and_gap_reset_history(self):
        pipeline = CalibratedWhiteLineSegmenter()
        pipeline.process(field(), 10, 400., world_to_image=H, scene_id='A')
        scene = pipeline.process(field(), 0, 0., world_to_image=H, scene_id='B')
        self.assertEqual(scene.diagnostics['reset_reason'], 'scene_changed')
        gap = pipeline.process(field(), 1, 500., world_to_image=H, scene_id='B')
        self.assertEqual(gap.diagnostics['reset_reason'], 'timestamp_gap')
        self.assertFalse(any(r.diagnostics['temporal']['history_used'] for r in gap.regions))

    def test_untrusted_calibration_cannot_authorize_visibility_or_history(self):
        pipeline = CalibratedWhiteLineSegmenter()
        pipeline.process(field(), 0, 0., world_to_image=H)
        zero = pipeline.process(field(), 1, 40., world_to_image=H, calibration_confidence=0.)
        self.assertEqual(np.count_nonzero(zero.compose_full_frame_mask()), 0)
        recovered = pipeline.process(field(), 2, 80., world_to_image=H)
        self.assertFalse(any(r.diagnostics['temporal']['history_used'] for r in recovered.regions))

    def test_public_arrays_do_not_own_private_history(self):
        a, b = CalibratedWhiteLineSegmenter(), CalibratedWhiteLineSegmenter()
        public = a.process(field(), 0, 0., world_to_image=H)
        b.process(field(), 0, 0., world_to_image=H)
        for item in public.regions:
            item.visible_mask[:] = 0
            item.visible_confidence[:] = 0
            item.geometry.p0[:] = -999
        actual = a.process(field(), 1, 40., world_to_image=H).compose_full_frame_mask()
        expected = b.process(field(), 1, 40., world_to_image=H).compose_full_frame_mask()
        np.testing.assert_array_equal(actual, expected)

    def test_rejected_frame_does_not_consume_history(self):
        pipeline = CalibratedWhiteLineSegmenter()
        pipeline.process(field(), 0, 0., world_to_image=H)
        with self.assertRaises(ValueError):
            pipeline.process(field(), 1, 40., world_to_image=np.zeros((3, 3)))
        recovered = pipeline.process(field(), 1, 40., world_to_image=H)
        self.assertTrue(all(r.diagnostics['temporal']['history_used'] for r in recovered.regions))
        with self.assertRaises(ValueError):
            pipeline.process(field(), 1, 80., world_to_image=H)

    def test_camera_parameters_match_plane_homography_and_reject_backwards(self):
        intrinsic = np.array([[120., 0., 360.], [0., 120., 180.], [0., 0., 1.]])
        extrinsic = np.eye(4)
        extrinsic[2, 3] = 20.
        a = CalibratedWhiteLineSegmenter().process(field(), 0, 0., K=intrinsic, w2c=extrinsic)
        b = CalibratedWhiteLineSegmenter().process(field(), 0, 0., world_to_image=H)
        np.testing.assert_array_equal(a.compose_full_frame_mask(), b.compose_full_frame_mask())
        extrinsic[2, 3] = -20.
        behind = CalibratedWhiteLineSegmenter().process(field(), 0, 0., K=intrinsic, w2c=extrinsic)
        self.assertTrue(all(r.status == 'invalid_projection' for r in behind.regions))

    def test_partial_target_samples_visible_interval_without_extrapolating_slope(self):
        image = np.full((100, 100, 3), (40, 80, 40), np.uint8)
        image[:, 51:56] = 220
        prior = LineGeometry(np.array([50., -5000.]), np.array([50., 5000.]), 5., 5.)
        measured, diagnostics = _refine_finite_line(image, prior)
        self.assertIsNotNone(measured)
        self.assertEqual(diagnostics['reason'], 'finite_target_profiles')
        self.assertAlmostEqual(measured.p0[0], measured.p1[0], places=6)
        self.assertLess(abs(measured.p0[0] - 53.), 1.)

    def test_calibration_residual_recovery_stays_bounded(self):
        result = CalibratedWhiteLineSegmenter().process(field(offset=12.), 0, 0., world_to_image=H)
        for region in result.regions:
            self.assertEqual(region.status, 'visible')
            self.assertEqual(region.diagnostics['observation']['reason'], 'finite_target_profiles')
            residual = np.stack((region.geometry.p0, region.geometry.p1)) - region.projected_endpoints
            self.assertLess(np.max(np.linalg.norm(residual, axis=1)), 16.01)
            self.assertGreater(np.min(np.linalg.norm(residual, axis=1)), 10.)


if __name__ == '__main__':
    main()
