"""Synthetic contracts for camera motion, coordinate frames and track lifetime.

These checks establish implementation behavior, not football-video accuracy or
real-time throughput. No legacy ADV-LSD workload is needed for these tests.
"""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.motion import estimate_background_motion
from white_line.local_evidence import LocalLineObserver
from experiments.legacy.observations import LineGeometry, LineObservation, render_band
from white_line.tracker import TemporalLineTracker


class NoDetection:
    def __init__(self):
        self.shapes = []

    def detect(self, image):
        self.shapes.append(image.shape[:2])
        return np.zeros(image.shape[:2], np.uint8)


def image_with_line(geometry, shape=(180, 260)):
    image = np.empty((*shape, 3), np.uint8)
    image[:] = (35, 95, 42)
    if geometry is not None:
        image[render_band(shape, geometry) != 0] = (235, 235, 235)
    return image


def vertical_line(x=110., width=7., height=180):
    return LineGeometry([x, 0], [x, height - 1], width, width)


class TrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def tracker(self, **kwargs):
        return TemporalLineTracker(detector=NoDetection(), **kwargs)

    def test_background_mode_defaults_to_v3_spatial_and_robust_is_opt_in(self):
        default = self.tracker()
        robust = self.tracker(visibility_background_mode="robust_weak")
        self.assertEqual(default.visibility_background_mode, "v3")
        self.assertEqual(default.visibility_estimator.background_mode, "v3")
        self.assertEqual(robust.visibility_estimator.background_mode, "robust_weak")
        self.assertEqual(default.pixel_history_ms, 90.)
        self.assertEqual(robust.pixel_history_ms, 90.)
        self.assertEqual(default.pixel_off_threshold, .42)
        self.assertEqual(robust.pixel_off_threshold, .42)

    def test_background_mode_preserves_custom_estimator_and_legacy_visibility(self):
        custom = object()
        tracker = self.tracker(visibility_estimator=custom,
                               visibility_background_mode="robust_weak")
        self.assertIs(tracker.visibility_estimator, custom)
        with patch("white_line.soft_visibility.SoftVisibilityEstimator",
                   side_effect=AssertionError("Legacy visibility must not construct a soft estimator")):
            legacy = self.tracker(visibility_mode="legacy", visibility_background_mode="robust_weak")
        self.assertIsNone(legacy.visibility_estimator)
        for mode in ("adaptive", "legacy", "", None):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "visibility_background_mode"):
                self.tracker(visibility_background_mode=mode, visibility_estimator=custom)

    def test_visibility_configs_only_opt_in_to_different_spatial_backgrounds(self):
        root = Path(__file__).resolve().parents[2]
        configs = [json.loads((root / "configs" / filename).read_text(encoding="utf-8"))
                   for filename in ("visibility_soft.json", "visibility_robust_weak.json")]
        self.assertEqual(configs[0]["tracker"]["visibility_background_mode"], "v3")
        self.assertEqual(configs[1]["tracker"]["visibility_background_mode"], "robust_weak")
        for config in configs:
            tracker = self.tracker(**config["tracker"])
            self.assertEqual(tracker.visibility_estimator.background_mode,
                             config["tracker"].pop("visibility_background_mode"))
        self.assertEqual(configs[0], configs[1])

    def test_external_pan_and_zoom_follow_current_coordinates(self):
        tracker = self.tracker()
        geometry = vertical_line()
        first = tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        self.assertEqual(first.status, "TRACKING")
        transform = np.array([[1.08, 0., 17.], [0., 1.08, -6.], [0., 0., 1.]])
        expected = geometry.transformed(transform)
        image = image_with_line(expected)
        untouched = image.copy()
        result = tracker.process(image, 1, 40., motion_h=transform)
        self.assertEqual(result.status, "TRACKING")
        self.assertTrue(result.measured)
        self.assertLess(abs(result.geometry.midpoint[0] - expected.midpoint[0]), 1.)
        self.assertLess(abs(result.geometry.width - expected.width), 2.)
        np.testing.assert_array_equal(image, untouched)

    def test_moving_roi_does_not_move_global_line(self):
        tracker = self.tracker()
        geometry = vertical_line(130.)
        image = image_with_line(geometry)
        first = tracker.process(image, 0, 0., roi_bbox=(80, 0, 175, 180),
                                initial_geometry=geometry)
        second = tracker.process(image, 1, 40., roi_bbox=(105, 25, 210, 155),
                                 motion_h=np.eye(3))
        self.assertEqual(second.status, "TRACKING")
        self.assertLess(abs(first.geometry.midpoint[0] - second.geometry.midpoint[0]), .3)
        self.assertLess(abs(second.geometry.midpoint[0] - 130.), 1.)
        self.assertEqual(int(second.visible_mask[:25].sum()), 0)
        self.assertEqual(int(second.visible_mask[:, :105].sum()), 0)

    def test_missing_evidence_only_holds_geometry_for_bounded_time(self):
        tracker = self.tracker(max_prediction_ms=100., max_gap_ms=300.)
        geometry = vertical_line()
        tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        blank = image_with_line(None)
        missing = tracker.process(blank, 1, 40., motion_h=np.eye(3))
        self.assertEqual(missing.status, "DEGRADED")
        self.assertFalse(missing.measured)
        self.assertGreater(int(missing.geometry_band.sum()), 0)
        self.assertEqual(int(missing.visible_mask.sum()), 0)
        lost = tracker.process(blank, 2, 120., motion_h=np.eye(3))
        self.assertEqual(lost.status, "LOST")
        self.assertIsNone(lost.geometry)
        self.assertEqual(int(lost.geometry_band.sum()), 0)

    def test_unreliable_motion_does_not_display_frozen_geometry(self):
        tracker = self.tracker()
        geometry = vertical_line()
        tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        result = tracker.process(image_with_line(None), 1, 40.)
        self.assertFalse(result.motion["valid"])
        self.assertEqual(result.status, "LOST")
        self.assertEqual(int(result.geometry_band.sum()), 0)

    def test_occlusion_has_no_visible_mask_even_when_geometry_survives(self):
        tracker = self.tracker()
        geometry = vertical_line()
        image = image_with_line(geometry)
        tracker.process(image, 0, 0., initial_geometry=geometry)
        blocked = np.zeros(image.shape[:2], np.uint8)
        blocked[50:115, 90:130] = 255
        result = tracker.process(image, 1, 40., motion_h=np.eye(3), occlusion_mask=blocked)
        self.assertIsNotNone(result.geometry)
        self.assertEqual(int(result.visible_mask[blocked != 0].sum()), 0)
        self.assertGreater(int(result.visible_mask.sum()), 0)
        all_blocked = tracker.process(image, 2, 80., motion_h=np.eye(3),
                                      occlusion_mask=np.ones(image.shape[:2], np.uint8))
        self.assertEqual(all_blocked.status, "DEGRADED")
        self.assertEqual(int(all_blocked.visible_mask.sum()), 0)

    def test_cut_shape_change_and_time_gap_clear_old_geometry(self):
        geometry = vertical_line()
        for kind in ("cut", "shape", "gap"):
            with self.subTest(kind=kind):
                tracker = self.tracker()
                tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
                blank = image_with_line(None, (160, 250) if kind == "shape" else (180, 260))
                result = tracker.process(blank, 1, 400. if kind == "gap" else 40.,
                                         motion_h=np.eye(3), force_cut=kind == "cut")
                self.assertTrue(result.reset_reason)
                self.assertIsNone(result.geometry)
                self.assertEqual(int(result.visible_mask.sum()), 0)
                self.assertEqual(int(result.geometry_band.sum()), 0)

    def test_initial_prior_requires_current_evidence(self):
        tracker = self.tracker()
        result = tracker.process(image_with_line(None), 0, 0., initial_geometry=vertical_line())
        self.assertIsNone(result.geometry)
        self.assertFalse(result.measured)
        self.assertEqual(result.status, "SEARCH")

    def test_invalid_order_rejected_and_stream_remains_usable(self):
        tracker = self.tracker()
        geometry = vertical_line()
        image = image_with_line(geometry)
        tracker.process(image, 5, 200., initial_geometry=geometry)
        for frame_id, timestamp in ((5, 240.), (6, 200.), (4, 250.), (6, float("nan"))):
            with self.subTest(frame_id=frame_id, timestamp=timestamp):
                with self.assertRaises(ValueError):
                    tracker.process(image, frame_id, timestamp)
        result = tracker.process(image, 6, 240., motion_h=np.eye(3))
        self.assertEqual(result.status, "TRACKING")
        with self.assertRaises(ValueError):
            tracker.process(image, 7, 280., motion_h=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            tracker.process(image, 7, 280., occlusion_mask=np.zeros((2, 3), np.uint8))

    def test_reacquisition_input_size_and_frequency_are_bounded(self):
        detector = NoDetection()
        tracker = TemporalLineTracker(detector=detector, max_reacquire_edge=128,
                                      reacquire_interval_ms=100.)
        blank = image_with_line(None)
        for index, timestamp in enumerate((0., 40., 80., 120.)):
            tracker.process(blank, index, timestamp, motion_h=np.eye(3))
        self.assertEqual(len(detector.shapes), 2)
        self.assertTrue(all(max(shape) <= 128 for shape in detector.shapes))

    def test_current_observation_cannot_jump_to_neighbouring_line(self):
        geometry = vertical_line(110.)
        adjacent = vertical_line(121.)
        tracker = self.tracker()
        tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        result = tracker.process(image_with_line(adjacent), 1, 40., motion_h=np.eye(3))
        self.assertFalse(result.measured)
        self.assertEqual(result.status, "DEGRADED")
        self.assertIn("association_rejected:distance", result.reason)
        self.assertLess(abs(result.geometry.midpoint[0] - 110.), 1.)
        # The gate is explicit configuration, not a fixed hidden assumption.
        relaxed = self.tracker(association_distance_px=14.)
        relaxed.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        accepted = relaxed.process(image_with_line(adjacent), 1, 40., motion_h=np.eye(3))
        self.assertTrue(accepted.measured)

    def test_width_jump_is_rejected_but_initial_prior_can_be_corrected(self):
        tracker = self.tracker()
        seed = vertical_line(100.)
        actual = vertical_line(110.)
        first = tracker.process(image_with_line(actual), 0, 0., initial_geometry=seed)
        self.assertTrue(first.measured)
        self.assertLess(abs(first.geometry.midpoint[0] - 110.), 1.)
        wide = vertical_line(110., width=22.)
        result = tracker.process(image_with_line(wide), 1, 40., motion_h=np.eye(3))
        self.assertFalse(result.measured)
        self.assertIn("association_rejected:width_ratio", result.reason)
        self.assertLess(result.geometry.width, 12.)

    def test_reacquisition_cannot_bypass_current_target_association(self):
        class NeighbourDetector(NoDetection):
            def detect(self, image):
                self.shapes.append(image.shape[:2])
                return render_band(image.shape, vertical_line(121., height=image.shape[0]))

        detector = NeighbourDetector()
        tracker = TemporalLineTracker(detector=detector)
        geometry = vertical_line(110.)
        tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        result = tracker.process(image_with_line(vertical_line(121.)), 1, 40., motion_h=np.eye(3))
        self.assertEqual(len(detector.shapes), 1)
        self.assertFalse(result.measured)
        self.assertEqual(result.status, "DEGRADED")
        self.assertIn("reacquisition_association_rejected:distance", result.reason)
        self.assertLess(abs(result.geometry.midpoint[0] - 110.), 1.)

    def test_visibility_failure_rolls_back_state_and_same_frame_can_retry(self):
        class FailOnceObserver(LocalLineObserver):
            fail = False

            def visible_mask(self, *args, **kwargs):
                if self.fail:
                    self.fail = False
                    raise RuntimeError("injected visibility failure")
                return super().visible_mask(*args, **kwargs)

        observer = FailOnceObserver()
        tracker = self.tracker(observer=observer, visibility_mode="legacy")
        original = vertical_line()
        tracker.process(image_with_line(original), 0, 0., initial_geometry=original)
        previous_frame = tracker._previous_frame
        before = tracker._geometry.to_dict()
        transform = np.array([[1., 0., 5.], [0., 1., 0.], [0., 0., 1.]])
        moved = original.transformed(transform)
        image = image_with_line(moved)
        observer.fail = True
        with self.assertRaisesRegex(RuntimeError, "injected visibility failure"):
            tracker.process(image, 1, 40., motion_h=transform)
        self.assertIs(tracker._previous_frame, previous_frame)
        self.assertEqual(tracker._geometry.to_dict(), before)
        self.assertEqual((tracker._frame_id, tracker._timestamp_ms), (0, 0.))
        retried = tracker.process(image, 1, 40., motion_h=transform)
        self.assertTrue(retried.measured)
        self.assertLess(abs(retried.geometry.midpoint[0] - moved.midpoint[0]), 1.)

    def test_reacquisition_failure_does_not_consume_interval_or_frame(self):
        class FailOnceDetector(NoDetection):
            def detect(self, image):
                self.shapes.append(image.shape[:2])
                if len(self.shapes) == 1:
                    raise RuntimeError("injected detection failure")
                return np.zeros(image.shape[:2], np.uint8)

        detector = FailOnceDetector()
        tracker = TemporalLineTracker(detector=detector)
        blank = image_with_line(None)
        with self.assertRaisesRegex(RuntimeError, "injected detection failure"):
            tracker.process(blank, 0, 0.)
        self.assertEqual(tracker._last_reacquire_ms, -float("inf"))
        self.assertIsNone(tracker._frame_id)
        result = tracker.process(blank, 0, 0.)
        self.assertEqual(len(detector.shapes), 2)
        self.assertEqual(result.status, "SEARCH")

    def test_invalid_mutated_seed_cannot_partially_reset_an_existing_track(self):
        tracker = self.tracker()
        geometry = vertical_line()
        image = image_with_line(geometry)
        tracker.process(image, 0, 0., initial_geometry=geometry)
        previous_frame = tracker._previous_frame
        before = tracker._geometry.to_dict()
        invalid = vertical_line()
        invalid.p0[0] = np.nan
        for seed in (invalid, object()):
            with self.assertRaises(ValueError):
                tracker.process(image, 1, 40., force_cut=True, initial_geometry=seed)
            self.assertIs(tracker._previous_frame, previous_frame)
            self.assertEqual(tracker._geometry.to_dict(), before)
            self.assertEqual(tracker._frame_id, 0)

    def test_result_geometry_does_not_alias_internal_state(self):
        tracker = self.tracker()
        geometry = vertical_line()
        image = image_with_line(geometry)
        result = tracker.process(image, 0, 0., initial_geometry=geometry)
        before = tracker._geometry.to_dict()
        self.assertIsNot(result.geometry, tracker._geometry)
        self.assertFalse(np.shares_memory(result.geometry.p0, tracker._geometry.p0))
        result.geometry.p0[:] = -999
        result.geometry.width0 = 2000
        self.assertEqual(tracker._geometry.to_dict(), before)
        next_result = tracker.process(image, 1, 40., motion_h=np.eye(3))
        self.assertTrue(next_result.measured)
        self.assertLess(abs(next_result.geometry.midpoint[0] - geometry.midpoint[0]), 1.)

    def test_lost_search_prior_recovers_before_lsd_interval_with_current_evidence(self):
        detector = NoDetection()
        tracker = TemporalLineTracker(detector=detector, reacquire_interval_ms=250.)
        geometry = vertical_line(110.)
        tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        blank = image_with_line(None)
        lost = tracker.process(blank, 1, 40.)
        self.assertEqual(lost.status, "LOST")
        self.assertIsNone(lost.geometry)
        self.assertIsNotNone(tracker._search_geometry)
        self.assertEqual(len(detector.shapes), 1)
        translation = np.array([[1., 0., 5.], [0., 1., 0.], [0., 0., 1.]])
        still_lost = tracker.process(blank, 2, 80., motion_h=translation)
        # Reliable motion can move the hidden hint, but cannot turn it into output.
        self.assertIsNone(still_lost.geometry)
        self.assertEqual(int(still_lost.geometry_band.sum()), 0)
        self.assertEqual(int(still_lost.visible_mask.sum()), 0)
        self.assertEqual(still_lost.visibility_status, "unknown")
        self.assertLess(abs(tracker._search_geometry.midpoint[0] - 115.), 1.)
        restored_line = vertical_line(120.)
        restored = tracker.process(image_with_line(restored_line), 3, 120., motion_h=translation)
        self.assertEqual(restored.status, "TRACKING")
        self.assertTrue(restored.measured)
        self.assertIn("recovered_from_search_prior:", restored.reason)
        self.assertLess(abs(restored.geometry.midpoint[0] - 120.), 1.)
        self.assertEqual(len(detector.shapes), 1)

    def test_search_prior_still_requires_target_association(self):
        tracker = self.tracker()
        geometry = vertical_line(110.)
        tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        tracker.process(image_with_line(None), 1, 40.)
        neighbour = tracker.process(image_with_line(vertical_line(121.)), 2, 80.,
                                     motion_h=np.eye(3))
        self.assertFalse(neighbour.measured)
        self.assertIsNone(neighbour.geometry)
        self.assertIn("association_rejected:distance", neighbour.reason)
        self.assertEqual(int(neighbour.geometry_band.sum()), 0)

    def test_search_prior_ttl_uses_last_measurement_not_motion_updates(self):
        detector = NoDetection()
        tracker = TemporalLineTracker(detector=detector, max_search_age_ms=100.,
                                      reacquire_interval_ms=1000., max_gap_ms=500.)
        geometry = vertical_line()
        tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
        blank = image_with_line(None)
        tracker.process(blank, 1, 40.)
        tracker.process(blank, 2, 80., motion_h=np.eye(3))
        self.assertIsNotNone(tracker._search_geometry)
        expired = tracker.process(image_with_line(geometry), 3, 120., motion_h=np.eye(3))
        self.assertIsNone(tracker._search_geometry)
        self.assertIsNone(expired.geometry)
        self.assertFalse(expired.measured)
        self.assertEqual(len(detector.shapes), 1)

    def test_search_prior_is_cleared_by_cut_shape_gap_and_reset(self):
        for kind in ("cut", "shape", "gap", "reset"):
            with self.subTest(kind=kind):
                tracker = self.tracker(max_search_age_ms=1000.)
                geometry = vertical_line()
                tracker.process(image_with_line(geometry), 0, 0., initial_geometry=geometry)
                tracker.process(image_with_line(None), 1, 40.)
                self.assertIsNotNone(tracker._search_geometry)
                if kind == "reset":
                    tracker.reset()
                else:
                    blank = image_with_line(None, (160, 250) if kind == "shape" else (180, 260))
                    result = tracker.process(blank, 2, 400. if kind == "gap" else 80.,
                                             motion_h=np.eye(3), force_cut=kind == "cut")
                    self.assertTrue(result.reset_reason)
                    self.assertIsNone(result.geometry)
                self.assertIsNone(tracker._search_geometry)

    def test_unmeasured_geometry_never_authorizes_visible_mask(self):
        class AdversarialVisibilityObserver(LocalLineObserver):
            fail_measurement = False
            visible_calls = 0

            def measure(self, *args, **kwargs):
                if self.fail_measurement:
                    return LineObservation(None, 0., 0., 0., "no_current_support")
                return super().measure(*args, **kwargs)

            def visible_mask(self, image, geometry, occlusion_mask=None):
                self.visible_calls += 1
                return np.full(image.shape[:2], 255, np.uint8)

        observer = AdversarialVisibilityObserver()
        tracker = self.tracker(observer=observer, visibility_mode="legacy")
        geometry = vertical_line()
        image = image_with_line(geometry)
        first = tracker.process(image, 0, 0., initial_geometry=geometry)
        self.assertEqual(first.visibility_status, "appearance_supported")
        observer.fail_measurement = True
        result = tracker.process(image, 1, 40., motion_h=np.eye(3))
        self.assertEqual(result.status, "DEGRADED")
        self.assertFalse(result.measured)
        self.assertGreater(int(result.geometry_band.sum()), 0)
        self.assertEqual(int(result.visible_mask.sum()), 0)
        self.assertEqual(result.visibility_status, "unknown")
        self.assertEqual(observer.visible_calls, 1)

    def test_reacquisition_refinement_scales_seed_uncertainty_back_to_roi_pixels(self):
        roi = (500, 0, 980, 1080)
        truth = LineGeometry([590., 0.], [820., 1079.], 24., 28.)
        image = image_with_line(truth, (1080, 1440))
        # Simulate a coarse detector selecting a narrow side of a broad stripe.
        # This is a deterministic detector stub, not a reference to saved footage.
        local = truth.translated(-roi[0], -roi[1])
        seed = LineGeometry(local.p0 + 11. * local.normal,
                            local.p1 + 11. * local.normal, 8., 8.)

        class CoarseSeedDetector:
            def detect(self, image):
                transform = np.diag([image.shape[1] / 480., image.shape[0] / 1080., 1.])
                return render_band(image.shape, seed.transformed(transform))

        class RadiusObserver(LocalLineObserver):
            def __init__(self):
                super().__init__()
                self.radii = []

            def measure(self, *args, **kwargs):
                self.radii.append(kwargs["search_radius"])
                return super().measure(*args, **kwargs)

        observer = RadiusObserver()
        tracker = TemporalLineTracker(detector=CoarseSeedDetector(), observer=observer)
        result = tracker.process(image, 0, 0., roi_bbox=roi)
        self.assertEqual(tracker._reacquire_size(roi)[0], (284, 640))
        self.assertEqual(len(observer.radii), 1)
        self.assertAlmostEqual(observer.radii[0], 12. * max(480. / 284., 1080. / 640.))
        self.assertTrue(result.measured)
        self.assertEqual(result.status, "TRACKING")
        self.assertLess(abs((result.geometry.midpoint - truth.midpoint) @ truth.normal), 1.)
        self.assertLess(abs(result.geometry.width - truth.width), 2.)


class MotionTests(unittest.TestCase):
    def textured_scene(self):
        rng = np.random.default_rng(42)
        image = np.zeros((240, 320, 3), np.uint8)
        image[:] = (30, 85, 35)
        for x, y in rng.integers([12, 12], [308, 228], size=(120, 2)):
            value = int(rng.integers(90, 240))
            cv2.circle(image, (int(x), int(y)), 3, (value, value, value), -1)
        return image

    def test_sparse_motion_recovers_pan_and_zoom(self):
        original = self.textured_scene()
        matrix = np.array([[1.035, 0., 5.], [0., 1.035, -4.], [0., 0., 1.]])
        moved = cv2.warpPerspective(original, matrix, (320, 240))
        result = estimate_background_motion(original, moved, max_edge=200)
        self.assertTrue(result.valid, result.to_dict())
        probe = np.array([[40, 40, 1], [160, 120, 1], [270, 190, 1]], dtype=float)
        expected, actual = probe @ matrix.T, probe @ result.matrix.T
        self.assertLess(float(np.max(np.linalg.norm(expected[:, :2] - actual[:, :2], axis=1))), 1.)

    def test_invalid_background_and_degenerate_line_support_are_rejected(self):
        image = self.textured_scene()
        excluded = np.zeros(image.shape[:2], np.uint8)
        self.assertFalse(estimate_background_motion(image, image, excluded, excluded).valid)
        single_line = image_with_line(vertical_line())
        self.assertFalse(estimate_background_motion(single_line, single_line).valid)


if __name__ == "__main__":
    unittest.main()
