"""Pixel-history integration contracts independent of appearance calibration.

Controlled evidence and motion isolate coordinate direction, hard current-frame
gates, history lifetime and state ownership. They do not establish real-video
segmentation accuracy or throughput.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.motion import MotionEstimate
from experiments.legacy.observations import LineGeometry, LineObservation, render_band
from white_line.tracker import TemporalLineTracker


ROOT = Path(__file__).resolve().parents[2]
SHAPE = (96, 144)
MARKER = (slice(30, 34), slice(70, 73))


@dataclass
class ControlledEvidence:
    confidence: np.ndarray
    search_mask: np.ndarray
    eligible: np.ndarray
    diagnostics: dict
    structural_support: np.ndarray | None = None


class NoDetection:
    def detect(self, image):
        return np.zeros(image.shape[:2], np.uint8)


class ControlledObserver:
    measured = True

    def measure(self, image, geometry, **kwargs):
        return LineObservation(geometry if self.measured else None,
                               .95 if self.measured else 0., 1., 0., "controlled")


class ControlledEstimator:
    """Return views, deliberately giving the tracker no input-array ownership."""

    def __init__(self, shape=SHAPE):
        self.set_fields(shape=shape)
        self.roi = None
        self.calls = []
        self.error = None

    def set_fields(self, value=0., shape=SHAPE):
        self.confidence = np.full(shape, value, np.float32)
        self.search = np.full(shape, 255, np.uint8)
        self.eligible = np.ones(shape, bool)
        self.structural_support = None

    def compute(self, image, geometry, *, occlusion_mask=None, uncertainty_px=0.):
        self.calls.append((image.shape[:2], geometry, occlusion_mask, uncertainty_px))
        if self.error is not None:
            raise self.error
        if self.roi is None:
            selection = (slice(None), slice(None))
        else:
            x0, y0, x1, y1 = self.roi
            selection = (slice(y0, y1), slice(x0, x1))
        confidence = self.confidence[selection]
        if confidence.shape != image.shape[:2]:
            raise AssertionError("Test evidence must match the requested ROI")
        return ControlledEvidence(confidence, self.search[selection],
                                  self.eligible[selection], {"controlled": True},
                                  None if self.structural_support is None
                                  else self.structural_support[selection])


class BoundedControlledEstimator(ControlledEstimator):
    """Expose an optional processing crop in the caller ROI's coordinates."""

    def processing_bounds(self, shape, geometry, *, uncertainty_px=0.):
        x0, y0, x1, y1 = self.user_roi
        if shape != (y1 - y0, x1 - x0):
            raise AssertionError("processing_bounds must receive the user ROI shape")
        sx0, sy0, sx1, sy1 = self.bounds
        self.roi = (x0 + sx0, y0 + sy0, x0 + sx1, y0 + sy1)
        return self.bounds


class ComputeOnlyEstimator:
    """Keep the real estimator's compute path, without its optional crop API."""

    def __init__(self, estimator):
        self.estimator = estimator

    def compute(self, *args, **kwargs):
        return self.estimator.compute(*args, **kwargs)


class FailOnCopyFrame(np.ndarray):
    """Fail on frame commit, after fusion has replaced the pixel-history fields."""

    def copy(self, *args, **kwargs):
        raise RuntimeError("frame commit failed")


def frame(shape=SHAPE):
    result = np.empty((*shape, 3), np.uint8)
    result[:] = (35, 95, 42)
    return result


def geometry(shape=SHAPE):
    return LineGeometry([70., 0.], [70., shape[0] - 1.], 12., 12.)


class PixelTemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def make_tracker(self, **kwargs):
        estimator = ControlledEstimator()
        observer = ControlledObserver()
        tracker = TemporalLineTracker(detector=NoDetection(), observer=observer,
                                      visibility_estimator=estimator, **kwargs)
        return tracker, estimator, observer

    def seed(self, tracker, estimator, *, roi=None):
        estimator.confidence[MARKER] = .9
        estimator.roi = roi
        result = tracker.process(frame(), 0, 0., roi_bbox=roi,
                                 initial_geometry=geometry())
        self.assertTrue(result.measured)
        self.assertTrue(np.all(result.visible_mask[MARKER] == 255))
        return result

    def test_previous_to_current_translation_does_not_leave_old_pixels(self):
        tracker, estimator, _ = self.make_tracker()
        self.seed(tracker, estimator)
        estimator.confidence[:] = .5
        motion = np.array([[1., 0., 6.], [0., 1., 3.], [0., 0., 1.]])
        result = tracker.process(frame(), 1, 33., motion_h=motion)
        shifted = (slice(33, 37), slice(76, 79))
        self.assertTrue(result.visibility_diagnostics["history_used"])
        self.assertEqual(result.visibility_diagnostics["history_pixels"], 12)
        self.assertTrue(np.all(result.visible_confidence[shifted] > .7))
        self.assertTrue(np.all(result.visible_mask[shifted] == 255))
        np.testing.assert_array_equal(result.visible_confidence[MARKER], .5)
        self.assertFalse(result.visible_mask[MARKER].any())

    def test_moving_roi_uses_global_history_coordinates(self):
        tracker, estimator, _ = self.make_tracker()
        self.seed(tracker, estimator, roi=(10, 5, 110, 75))
        estimator.confidence[:] = .5
        estimator.roi = (30, 10, 130, 80)
        result = tracker.process(frame(), 1, 33., roi_bbox=estimator.roi,
                                 motion_h=np.eye(3))
        self.assertTrue(np.all(result.visible_confidence[MARKER] > .7))
        self.assertTrue(np.all(result.visible_mask[MARKER] == 255))
        self.assertEqual(result.visibility_diagnostics["history_pixels"], 12)
        self.assertFalse(result.visible_confidence[:10].any())
        self.assertFalse(result.visible_confidence[:, :30].any())
        self.assertFalse(result.search_band[80:].any())
        self.assertFalse(result.search_band[:, 130:].any())
        self.assertAlmostEqual(estimator.calls[-1][1].midpoint[0], 40.)

    def test_local_history_origin_with_moving_processing_box_roi_and_camera(self):
        estimator = BoundedControlledEstimator()
        tracker = TemporalLineTracker(detector=NoDetection(), observer=ControlledObserver(),
                                      visibility_estimator=estimator)
        estimator.user_roi = (10, 5, 110, 75)
        estimator.bounds = (20, 12, 85, 65)
        self.seed(tracker, estimator, roi=estimator.user_roi)
        self.assertEqual(tracker._pixel_origin, (30, 17))
        self.assertEqual(tracker._pixel_confidence.shape, (53, 65))
        estimator.confidence[:] = .5
        estimator.user_roi = (30, 10, 130, 80)
        estimator.bounds = (12, 10, 75, 60)
        motion = np.array([[1., 0., 6.], [0., 1., 3.], [0., 0., 1.]])
        prior_history = tracker._pixel_confidence
        with self.assertRaisesRegex(RuntimeError, "frame commit failed"):
            tracker.process(frame().view(FailOnCopyFrame), 1, 33.,
                            roi_bbox=estimator.user_roi, motion_h=motion)
        self.assertEqual(tracker._pixel_origin, (30, 17))
        self.assertIs(tracker._pixel_confidence, prior_history)
        result = tracker.process(frame(), 1, 33., roi_bbox=estimator.user_roi,
                                 motion_h=motion)
        shifted = (slice(33, 37), slice(76, 79))
        self.assertEqual(result.visibility_diagnostics["history_pixels"], 12)
        self.assertTrue(np.all(result.visible_confidence[shifted] > .7))
        self.assertTrue(np.all(result.visible_mask[shifted] == 255))
        np.testing.assert_array_equal(result.visible_confidence[MARKER], .5)
        self.assertFalse(result.visible_mask[MARKER].any())
        self.assertEqual(tracker._pixel_origin, (42, 20))
        self.assertEqual(tracker._pixel_confidence.shape, (50, 63))
        self.assertEqual(result.visible_confidence.shape, SHAPE)
        self.assertEqual(result.visibility_diagnostics["processing_bbox_full_frame"],
                         [42, 20, 105, 70])
        self.assertFalse(result.visible_confidence[:20].any())
        self.assertFalse(result.visible_confidence[:, :42].any())
        self.assertFalse(result.visible_confidence[70:].any())
        self.assertFalse(result.visible_confidence[:, 105:].any())
        self.assertAlmostEqual(estimator.calls[-1][1].midpoint[0], 34.)
        np.testing.assert_array_equal(tracker._pixel_confidence,
                                      result.visible_confidence[20:70, 42:105])
        np.testing.assert_array_equal(tracker._pixel_weak_age[13:17, 34:37], 33.)
        self.assertEqual(float(tracker._pixel_weak_age.sum()), 12 * 33.)
        self.assertFalse(np.shares_memory(tracker._pixel_confidence,
                                         result.visible_confidence))

    def test_real_estimator_local_history_matches_uncropped_compute_wrapper(self):
        from white_line.soft_visibility import SoftVisibilityEstimator

        trackers = [TemporalLineTracker(
            detector=NoDetection(), observer=ControlledObserver(),
            visibility_estimator=estimator) for estimator in (
                SoftVisibilityEstimator(), ComputeOnlyEstimator(SoftVisibilityEstimator()))]
        motion = np.array([[1., 0., 6.], [0., 1., 3.], [0., 0., 1.]])
        for index, roi in enumerate(((10, 5, 130, 90), (25, 10, 140, 94))):
            line = geometry() if index == 0 else geometry().transformed(motion)
            image = frame()
            image[render_band(SHAPE, line) != 0] = (220, 220, 220)
            occlusion = np.zeros(SHAPE, np.uint8)
            if index:
                occlusion[40:46, 73:80] = 255
            results = [tracker.process(
                image, index, 33. * index, roi_bbox=roi, occlusion_mask=occlusion,
                initial_geometry=line if index == 0 else None,
                motion_h=motion if index else None) for tracker in trackers]
            self.assertTrue(all(result.measured for result in results))
            self.assertTrue(results[0].visible_mask.any())
            np.testing.assert_array_equal(results[0].visible_mask, results[1].visible_mask)
            np.testing.assert_array_equal(results[0].search_band, results[1].search_band)
            np.testing.assert_allclose(results[0].visible_confidence,
                                       results[1].visible_confidence, atol=1e-6, rtol=0)
            self.assertEqual(results[0].visibility_diagnostics["history_used"], bool(index))
            self.assertEqual(results[1].visibility_diagnostics["history_used"], bool(index))
        self.assertLess(trackers[0]._pixel_confidence.size, trackers[1]._pixel_confidence.size)

    def test_subpixel_warp_does_not_dilute_stripe_edges_with_unknown_history(self):
        tracker, estimator, _ = self.make_tracker()
        estimator.confidence[30:34, 70] = .9
        first = tracker.process(frame(), 0, 0., initial_geometry=geometry())
        self.assertTrue(np.all(first.visible_mask[30:34, 70] == 255))
        estimator.confidence[:] = .6
        estimator.eligible[:] = False
        estimator.eligible[30:34, 70:72] = True
        motion = np.array([[1., 0., .5], [0., 1., 0.], [0., 0., 1.]])
        result = tracker.process(frame(), 1, 33., motion_h=motion)
        # Both sides sample half of a supported historical pixel. Unknown zero
        # neighbors must reduce the history weight, not pull its score to .45.
        edges = result.visible_confidence[30:34, 70:72]
        self.assertTrue(np.all(edges > .6))
        self.assertTrue(np.all(edges < .9))
        self.assertTrue(np.all(result.visible_mask[30:34, 70:72] == 255))
        self.assertEqual(result.visibility_diagnostics["history_pixels"], 8)
        self.assertFalse(result.visible_confidence[~estimator.eligible].any())

    def test_subpixel_support_normalization_preserves_equal_threshold_scores(self):
        # Odd/even coordinates exercise nearest-mask tie rounding independently
        # of linear confidence interpolation. Equal scores must remain equal.
        for x in (70, 71):
            with self.subTest(x=x):
                tracker, estimator, _ = self.make_tracker()
                estimator.confidence[30, x] = np.float32(.58)
                tracker.process(frame(), 0, 0., initial_geometry=geometry())
                estimator.confidence[:] = 0
                estimator.confidence[30, x:x + 2] = np.float32(.58)
                estimator.eligible[:] = False
                estimator.eligible[30, x:x + 2] = True
                motion = np.array([[1., 0., .5], [0., 1., 0.], [0., 0., 1.]])
                result = tracker.process(frame(), 1, 33., motion_h=motion)
                np.testing.assert_allclose(result.visible_confidence[30, x:x + 2],
                                           np.float32(.58), atol=1e-7, rtol=0)
                self.assertTrue(np.all(result.visible_mask[30, x:x + 2] == 255))

    def test_half_pixel_weak_edges_are_independent_of_coordinate_parity(self):
        # Nearest-neighbour tie rounding can drop both samples of an odd-column
        # one-pixel line, yet duplicate an even-column line under the same warp.
        for x in (70, 71):
            with self.subTest(x=x):
                tracker, estimator, _ = self.make_tracker()
                estimator.confidence[30:34, x] = .9
                tracker.process(frame(), 0, 0., initial_geometry=geometry())
                estimator.confidence[:] = 0
                estimator.confidence[30:34, x:x + 2] = .5
                motion = np.array([[1., 0., .5], [0., 1., 0.], [0., 0., 1.]])
                result = tracker.process(frame(), 1, 33., motion_h=motion)
                self.assertTrue(np.all(result.visible_mask[30:34, x:x + 2] == 255))
                self.assertEqual(np.count_nonzero(result.visible_mask), 8)
                self.assertEqual(result.visibility_diagnostics['fractional_history_pixels'], 8)

    def test_less_than_half_visible_coverage_cannot_expand_weak_edges(self):
        tracker, estimator, _ = self.make_tracker()
        estimator.confidence[30:34, 71] = .9
        tracker.process(frame(), 0, 0., initial_geometry=geometry())
        estimator.confidence[:] = 0
        estimator.confidence[30:34, 71:73] = .5
        motion = np.array([[1., 0., .25], [0., 1., 0.], [0., 0., 1.]])
        result = tracker.process(frame(), 1, 33., motion_h=motion)
        self.assertTrue(result.visible_mask[30:34, 71].all())
        self.assertFalse(result.visible_mask[30:34, 72].any())
        self.assertEqual(np.count_nonzero(result.visible_mask), 4)

    def test_diagonal_corner_preserves_nearest_support_below_half_coverage(self):
        tracker, estimator, _ = self.make_tracker()
        estimator.confidence[30, 71] = .9
        tracker.process(frame(), 0, 0., initial_geometry=geometry())
        estimator.confidence[:] = 0
        estimator.confidence[30:32, 71:73] = .5
        # The nearest sample at (30,71) still selects the old paint pixel,
        # while its bilinear contribution is only (1-.40625)^2 ~= .353.
        # Requiring >=.5 everywhere would erode this diagonal corner. The
        # other three pixels have neither nearest nor half-footprint support.
        motion = np.array([[1., 0., .4], [0., 1., .4], [0., 0., 1.]])
        result = tracker.process(frame(), 1, 33., motion_h=motion)
        self.assertEqual(result.visible_mask[30, 71], 255)
        self.assertEqual(np.count_nonzero(result.visible_mask), 1)
        self.assertEqual(result.visibility_diagnostics['history_pixels'], 1)
        self.assertEqual(result.visibility_diagnostics['fractional_history_pixels'], 1)

    def test_half_pixel_weak_age_is_not_diluted_by_zero_neighbors(self):
        from white_line.pixel_temporal import fuse_confidence
        shape = (4, 5)
        current = np.zeros(shape, np.float32)
        current[1:3, 2:4] = .5
        evidence = ControlledEvidence(current, np.full(shape, 255, np.uint8),
                                      current > 0, {})
        previous = np.zeros(shape, np.float32)
        previous[1:3, 2] = .9
        mask = np.where(previous > 0, 255, 0).astype(np.uint8)
        age = np.where(previous > 0, 80., 0.).astype(np.float32)
        motion = np.array([[1., 0., .5], [0., 1., 0.], [0., 0., 1.]])
        _, result, details, _ = fuse_confidence(evidence, previous_confidence=previous,
            previous_mask=mask, previous_weak_age=age, motion_h=motion, dt_ms=33.)
        self.assertFalse(result.any())
        self.assertEqual(details['weak_expired_pixels'], 4)

    def test_search_support_outside_fitted_geometry_is_preserved(self):
        tracker, estimator, _ = self.make_tracker()
        outside = (40, 80)  # Fitted half-width is six pixels around x=70.
        estimator.confidence[outside] = .9
        result = tracker.process(frame(), 0, 0., initial_geometry=geometry())
        self.assertEqual(result.geometry_band[outside], 0)
        self.assertEqual(result.search_band[outside], 255)
        self.assertEqual(result.visible_mask[outside], 255)
        self.assertAlmostEqual(float(result.visible_confidence[outside]), .9, places=6)

    def test_current_eligibility_and_search_gate_override_history(self):
        for gate in ("eligible", "search"):
            with self.subTest(gate=gate):
                tracker, estimator, _ = self.make_tracker()
                self.seed(tracker, estimator)
                estimator.confidence[:] = .95
                getattr(estimator, gate)[MARKER] = 0
                result = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
                self.assertFalse(result.visible_mask[MARKER].any())
                self.assertFalse(result.visible_confidence[MARKER].any())
                self.assertFalse(tracker._pixel_confidence[MARKER].any())

    def test_occlusion_overrides_even_a_high_score_unmasked_estimator(self):
        tracker, estimator, _ = self.make_tracker()
        self.seed(tracker, estimator)
        estimator.confidence[:] = .95
        occluded = np.zeros(SHAPE, np.uint8)
        occluded[MARKER] = 255
        result = tracker.process(frame(), 1, 33., motion_h=np.eye(3),
                                 occlusion_mask=occluded)
        self.assertTrue(result.measured)
        self.assertFalse(result.visible_mask[MARKER].any())
        self.assertFalse(result.visible_confidence[MARKER].any())
        self.assertFalse(tracker._pixel_mask[MARKER].any())
        self.assertFalse(tracker._pixel_confidence[MARKER].any())
        self.assertEqual(result.visible_mask[40, 70], 255)
        np.testing.assert_array_equal(estimator.calls[-1][2], occluded)

    def test_hysteresis_applies_only_to_previously_visible_pixels(self):
        tracker, estimator, _ = self.make_tracker()
        estimator.confidence[30, 70] = .6
        estimator.confidence[30, 71] = .5
        first = tracker.process(frame(), 0, 0., initial_geometry=geometry())
        self.assertEqual(first.visible_mask[30, 70], 255)
        self.assertEqual(first.visible_mask[30, 71], 0)
        estimator.confidence[:] = .3
        result = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertGreater(result.visible_confidence[30, 70], .42)
        self.assertLess(result.visible_confidence[30, 70], .58)
        self.assertEqual(result.visible_mask[30, 70], 255)
        self.assertAlmostEqual(float(result.visible_confidence[30, 71]), .3, places=6)
        self.assertEqual(result.visible_mask[30, 71], 0)

    def test_continuous_weak_support_expires_then_strong_evidence_recovers_immediately(self):
        tracker, estimator, _ = self.make_tracker(pixel_max_weak_ms=100.)
        self.seed(tracker, estimator)
        estimator.confidence[:] = .45
        for index, timestamp in enumerate((33., 66., 99.), 1):
            result = tracker.process(frame(), index, timestamp, motion_h=np.eye(3))
            self.assertTrue(result.measured)
            self.assertTrue(np.all(result.visible_mask[MARKER] == 255))
            np.testing.assert_array_equal(tracker._pixel_weak_age[MARKER], timestamp)
            self.assertEqual(result.visibility_diagnostics["weak_expired_pixels"], 0)
        expired = tracker.process(frame(), 4, 133., motion_h=np.eye(3))
        self.assertTrue(expired.measured)
        self.assertFalse(expired.visible_mask[MARKER].any())
        self.assertFalse(expired.visible_confidence[MARKER].any())
        self.assertFalse(tracker._pixel_weak_age[MARKER].any())
        self.assertEqual(expired.visibility_diagnostics["weak_expired_pixels"], 12)
        # A further weak frame cannot restart the expired persistence interval.
        still_weak = tracker.process(frame(), 5, 166., motion_h=np.eye(3))
        self.assertFalse(still_weak.visible_mask[MARKER].any())
        self.assertFalse(tracker._pixel_weak_age[MARKER].any())
        estimator.confidence[MARKER] = .9
        recovered = tracker.process(frame(), 6, 199., motion_h=np.eye(3))
        self.assertTrue(np.all(recovered.visible_mask[MARKER] == 255))
        np.testing.assert_array_equal(recovered.visible_confidence[MARKER], np.float32(.9))
        self.assertFalse(tracker._pixel_weak_age[MARKER].any())

    def test_previously_invisible_weak_history_never_delays_new_strong_pixel(self):
        tracker, estimator, _ = self.make_tracker()
        estimator.confidence[MARKER] = .45
        first = tracker.process(frame(), 0, 0., initial_geometry=geometry())
        self.assertFalse(first.visible_mask.any())
        estimator.confidence[MARKER] = .6
        result = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertTrue(np.all(result.visible_mask[MARKER] == 255))
        np.testing.assert_array_equal(result.visible_confidence[MARKER], np.float32(.6))
        self.assertFalse(result.visibility_diagnostics["history_used"])
        self.assertFalse(tracker._pixel_weak_age.any())

    def test_dark_eligibility_or_occlusion_clears_weak_age_without_resurrection(self):
        for exclusion in ("dark", "occlusion"):
            with self.subTest(exclusion=exclusion):
                tracker, estimator, _ = self.make_tracker()
                self.seed(tracker, estimator)
                estimator.confidence[:] = .45
                weak = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
                self.assertTrue(np.all(weak.visible_mask[MARKER] == 255))
                np.testing.assert_array_equal(tracker._pixel_weak_age[MARKER], 33.)
                occlusion = None
                if exclusion == "dark":
                    estimator.confidence[MARKER] = 0
                    estimator.eligible[MARKER] = False
                else:
                    # Keep the callback optimistic to require the tracker veto.
                    estimator.confidence[MARKER] = .95
                    occlusion = np.zeros(SHAPE, np.uint8)
                    occlusion[MARKER] = 255
                removed = tracker.process(frame(), 2, 66., motion_h=np.eye(3),
                                          occlusion_mask=occlusion)
                self.assertFalse(removed.visible_mask[MARKER].any())
                self.assertFalse(removed.visible_confidence[MARKER].any())
                self.assertFalse(tracker._pixel_weak_age[MARKER].any())
                estimator.eligible[MARKER] = True
                estimator.confidence[MARKER] = .45
                weak_again = tracker.process(frame(), 3, 99., motion_h=np.eye(3))
                self.assertFalse(weak_again.visible_mask[MARKER].any())
                self.assertFalse(tracker._pixel_weak_age[MARKER].any())

    def test_invalid_motion_uses_current_evidence_without_old_threshold(self):
        tracker, estimator, _ = self.make_tracker()
        self.seed(tracker, estimator)
        estimator.confidence[:] = .5
        unavailable = MotionEstimate(None, False, "controlled_unavailable")
        with patch("white_line.tracker.estimate_background_motion", return_value=unavailable):
            result = tracker.process(frame(), 1, 33.)
        self.assertTrue(result.measured)
        self.assertFalse(result.motion["valid"])
        self.assertFalse(result.visibility_diagnostics["history_used"])
        np.testing.assert_array_equal(result.visible_confidence, .5)
        self.assertFalse(result.visible_mask.any())

    def test_soft_spatial_never_uses_temporal_support(self):
        tracker, estimator, _ = self.make_tracker(visibility_mode="soft_spatial")
        self.seed(tracker, estimator)
        estimator.confidence[:] = .5
        result = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertFalse(result.visibility_diagnostics["history_used"])
        np.testing.assert_array_equal(result.visible_confidence, .5)
        self.assertFalse(result.visible_mask.any())
        self.assertIsNone(tracker._pixel_confidence)
        self.assertIsNone(tracker._pixel_mask)
        self.assertIsNone(tracker._pixel_weak_age)

    def test_missing_measurement_clears_history_and_cannot_display_prediction(self):
        tracker, estimator, observer = self.make_tracker()
        self.seed(tracker, estimator)
        estimator.confidence[:] = .95
        observer.measured = False
        missing = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertEqual(missing.status, "DEGRADED")
        self.assertTrue(missing.geometry_band.any())
        self.assertEqual(missing.visibility_status, "unknown")
        self.assertFalse(missing.visible_mask.any())
        self.assertFalse(missing.visible_confidence.any())
        self.assertFalse(missing.search_band.any())
        self.assertEqual(len(estimator.calls), 1)
        self.assertIsNone(tracker._pixel_confidence)
        self.assertIsNone(tracker._pixel_mask)
        self.assertIsNone(tracker._pixel_weak_age)
        observer.measured = True
        estimator.confidence[:] = .5
        recovered = tracker.process(frame(), 2, 66., motion_h=np.eye(3))
        self.assertTrue(recovered.measured)
        self.assertFalse(recovered.visibility_diagnostics["history_used"])
        self.assertFalse(recovered.visible_mask.any())

    def test_reset_gap_cut_and_shape_change_discard_pixel_history(self):
        for reason in ("reset", "gap", "cut", "shape"):
            with self.subTest(reason=reason):
                tracker, estimator, _ = self.make_tracker()
                self.seed(tracker, estimator)
                shape = (100, 150) if reason == "shape" else SHAPE
                estimator.set_fields(.5, shape=shape)
                if reason == "reset":
                    tracker.reset()
                    self.assertIsNone(tracker._pixel_confidence)
                    self.assertIsNone(tracker._pixel_mask)
                    self.assertIsNone(tracker._pixel_weak_age)
                result = tracker.process(
                    frame(shape), 1, 300. if reason == "gap" else 33.,
                    motion_h=np.eye(3), force_cut=reason == "cut",
                    initial_geometry=geometry(shape))
                self.assertTrue(result.measured)
                if reason != "reset":
                    self.assertTrue(result.reset_reason)
                self.assertFalse(result.visibility_diagnostics["history_used"])
                np.testing.assert_array_equal(result.visible_confidence, .5)
                self.assertFalse(result.visible_mask.any())
                self.assertFalse(tracker._pixel_weak_age.any())

    def test_returned_arrays_and_estimator_inputs_do_not_alias_history(self):
        tracker, estimator, _ = self.make_tracker()
        result = self.seed(tracker, estimator)
        for returned, internal in ((result.visible_confidence, tracker._pixel_confidence),
                                   (result.visible_mask, tracker._pixel_mask)):
            self.assertFalse(np.shares_memory(returned, internal))
        original_evidence = estimator.confidence.copy()
        result.visible_confidence[:] = 0
        result.visible_mask[:] = 0
        result.search_band[:] = 0
        np.testing.assert_array_equal(estimator.confidence, original_evidence)
        self.assertTrue(np.all(estimator.search == 255))
        estimator.confidence[:] = .5
        next_result = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertTrue(np.all(next_result.visible_confidence[MARKER] > .7))
        self.assertTrue(np.all(next_result.visible_mask[MARKER] == 255))
        np.testing.assert_array_equal(estimator.confidence, .5)

    def test_visibility_callback_exception_rolls_back_and_can_retry_frame(self):
        tracker, estimator, _ = self.make_tracker()
        self.seed(tracker, estimator)
        old_confidence, old_mask = tracker._pixel_confidence, tracker._pixel_mask
        estimator.confidence[:] = .5
        estimator.error = RuntimeError("visibility callback failed")
        with self.assertRaisesRegex(RuntimeError, "visibility callback"):
            tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertIs(tracker._pixel_confidence, old_confidence)
        self.assertIs(tracker._pixel_mask, old_mask)
        self.assertEqual(tracker._frame_id, 0)
        estimator.error = None
        result = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertTrue(result.visibility_diagnostics["history_used"])
        self.assertTrue(np.all(result.visible_mask[MARKER] == 255))

    def test_late_commit_exception_restores_unmutated_pixel_state(self):
        tracker, estimator, _ = self.make_tracker()
        self.seed(tracker, estimator)
        saved = {name: getattr(tracker, name) for name in
                 ("_pixel_confidence", "_pixel_mask", "_pixel_weak_age",
                  "_previous_frame", "_geometry")}
        confidence_copy = tracker._pixel_confidence.copy()
        mask_copy = tracker._pixel_mask.copy()
        weak_age_copy = tracker._pixel_weak_age.copy()
        estimator.confidence[:] = .5
        failing_frame = frame().view(FailOnCopyFrame)
        with self.assertRaisesRegex(RuntimeError, "frame commit failed"):
            tracker.process(failing_frame, 1, 33., motion_h=np.eye(3))
        for name, value in saved.items():
            self.assertIs(getattr(tracker, name), value)
        self.assertEqual(tracker._frame_id, 0)
        self.assertEqual(tracker._timestamp_ms, 0.)
        np.testing.assert_array_equal(tracker._pixel_confidence, confidence_copy)
        np.testing.assert_array_equal(tracker._pixel_mask, mask_copy)
        np.testing.assert_array_equal(tracker._pixel_weak_age, weak_age_copy)
        result = tracker.process(frame(), 1, 33., motion_h=np.eye(3))
        self.assertTrue(np.all(result.visible_confidence[MARKER] > .7))

    def test_frozen_baseline_sources_match_recorded_original_hashes(self):
        expected = {
            "white_line/baseline.py": "be961eb5f8545849b9cb50a7cf50b2e41c9e7c9415d4191e5f88bb5259a2ed62",
            "white_line/legacy/lsd.py": "8c72b2c7f5cdd46b84146d892a9f9212a0104749fbdb7451d6667ca73bce0a96",
            "white_line/legacy/segment_utils.py": "8205b6649894148659e5cb917608913a254cdb3ecec4c0384d6509b3fe02e43d",
        }
        for relative, digest in expected.items():
            with self.subTest(path=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest)

    def set_structured_weak_marker(self, estimator, value=.5):
        estimator.confidence[:] = 0
        estimator.confidence[MARKER] = value
        estimator.structural_support = np.zeros(SHAPE, np.float32)
        estimator.structural_support[MARKER] = 1.

    def test_never_visible_weak_line_confirms_after_three_aligned_observations(self):
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        for index in range(8):
            result = tracker.process(frame(), index, index * 33.333,
                                     initial_geometry=geometry() if index == 0 else None,
                                     motion_h=None if index == 0 else np.eye(3))
            self.assertEqual(bool(result.visible_mask[MARKER].all()), index >= 2)
            self.assertTrue(np.all(tracker._pixel_pending.observations[MARKER]
                                   == min(index + 1, 3)))
            self.assertTrue(np.all(tracker._pixel_pending.age_ms[MARKER] <= 60.))
            self.assertFalse(tracker._pixel_weak_age.any())
            if index == 2:
                self.assertEqual(result.visibility_diagnostics['pending_newly_accepted_pixels'], 12)
        self.assertEqual(result.visibility_diagnostics['pending_confirmed_pixels'], 12)

    def test_weak_without_image_structure_or_minimum_score_never_accumulates(self):
        for support, score in ((None, .5), (.0, .5), (.59, .5), (1., .41)):
            with self.subTest(support=support, score=score):
                tracker, estimator, _ = self.make_tracker()
                self.set_structured_weak_marker(estimator, score)
                if support is None:
                    estimator.structural_support = None
                else:
                    estimator.structural_support[:] = support
                for index in range(8):
                    result = tracker.process(frame(), index, index * 33.,
                                             initial_geometry=geometry() if index == 0 else None,
                                             motion_h=None if index == 0 else np.eye(3))
                    self.assertFalse(result.visible_mask.any())
                    if tracker._pixel_pending is not None:
                        self.assertFalse(tracker._pixel_pending.observations.any())

    def test_pending_confirmation_uses_elapsed_time_for_25_and_30_fps(self):
        acceptance_times = []
        for fps in (25., 30.):
            tracker, estimator, _ = self.make_tracker(pixel_pending_confirm_ms=70.)
            self.set_structured_weak_marker(estimator)
            accepted_at = None
            for index in range(5):
                time = index * 1000. / fps
                result = tracker.process(frame(), index, time,
                                         initial_geometry=geometry() if index == 0 else None,
                                         motion_h=None if index == 0 else np.eye(3))
                if result.visible_mask[MARKER].all() and accepted_at is None:
                    accepted_at = time
            self.assertGreaterEqual(accepted_at, 70.)
            self.assertLess(accepted_at, 70. + 1000. / fps)
            acceptance_times.append(accepted_at)
        self.assertEqual(acceptance_times, [80., 100.])

    def test_pending_interruption_requires_fresh_continuous_evidence(self):
        for interruption in ('structure', 'dark', 'occlusion', 'wrong_motion', 'unknown', 'cut'):
            with self.subTest(interruption=interruption):
                tracker, estimator, observer = self.make_tracker()
                self.set_structured_weak_marker(estimator)
                tracker.process(frame(), 0, 0., initial_geometry=geometry())
                tracker.process(frame(), 1, 33., motion_h=np.eye(3))
                kwargs = {'motion_h': np.eye(3)}
                if interruption == 'structure':
                    estimator.structural_support[MARKER] = 0
                elif interruption == 'dark':
                    estimator.confidence[MARKER] = 0
                    estimator.eligible[MARKER] = False
                elif interruption == 'occlusion':
                    occlusion = np.zeros(SHAPE, np.uint8)
                    occlusion[MARKER] = 255
                    kwargs['occlusion_mask'] = occlusion
                elif interruption == 'wrong_motion':
                    kwargs['motion_h'] = np.array([[1., 0., 8.], [0., 1., 0.], [0., 0., 1.]])
                elif interruption == 'unknown':
                    observer.measured = False
                else:
                    kwargs.update(force_cut=True, initial_geometry=geometry())
                interrupted = tracker.process(frame(), 2, 66., **kwargs)
                self.assertFalse(interrupted.visible_mask.any())
                if tracker._pixel_pending is not None:
                    self.assertFalse(tracker._pixel_pending.age_ms.any())
                estimator.structural_support[MARKER] = 1.
                estimator.confidence[MARKER] = .5
                estimator.eligible[MARKER] = True
                observer.measured = True
                recovered = tracker.process(frame(), 3, 99., motion_h=np.eye(3))
                self.assertFalse(recovered.visible_mask.any())

    def test_confirmed_structure_loss_returns_to_bounded_weak_hysteresis(self):
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        for index in range(3):
            result = tracker.process(frame(), index, index * 33.,
                                     initial_geometry=geometry() if index == 0 else None,
                                     motion_h=None if index == 0 else np.eye(3))
        self.assertTrue(result.visible_mask[MARKER].all())
        estimator.structural_support[MARKER] = 0
        for offset in range(1, 5):
            result = tracker.process(frame(), offset + 2, (offset + 2) * 33., motion_h=np.eye(3))
            self.assertFalse(tracker._pixel_pending.observations.any())
            self.assertEqual(bool(result.visible_mask[MARKER].all()), offset <= 3)

    def test_mature_weak_line_survives_repeated_subpixel_round_trips(self):
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        estimator.confidence[:] = 0
        estimator.structural_support[:] = 0
        estimator.confidence[30:34, 71] = .5
        estimator.structural_support[30:34, 71] = 1.
        for index in range(3):
            result = tracker.process(frame(), index, index * 33.,
                                     initial_geometry=geometry() if index == 0 else None,
                                     motion_h=None if index == 0 else np.eye(3))
        self.assertEqual(np.count_nonzero(result.visible_mask), 4)
        for index in range(3, 15):
            half_shift = index % 2 == 1
            width = 2 if half_shift else 1
            estimator.confidence[:] = 0
            estimator.structural_support[:] = 0
            estimator.confidence[30:34, 71:71 + width] = .5
            estimator.structural_support[30:34, 71:71 + width] = 1.
            motion = np.array([[1., 0., .5 if half_shift else -.5],
                               [0., 1., 0.], [0., 0., 1.]])
            result = tracker.process(frame(), index, index * 33., motion_h=motion)
            self.assertEqual(np.count_nonzero(result.visible_mask), 4 * width)
            self.assertTrue(np.all(tracker._pixel_pending.observations[30:34, 71:71 + width] == 3))
            self.assertFalse(tracker._pixel_weak_age.any())

    def test_mature_weak_confirmation_tolerates_small_renewed_evidence_dips(self):
        for varying_field in ('structure', 'score'):
            with self.subTest(varying_field=varying_field):
                tracker, estimator, _ = self.make_tracker()
                self.set_structured_weak_marker(estimator)
                for index in range(15):
                    if index >= 3:
                        if varying_field == 'structure':
                            estimator.structural_support[MARKER] = .59 if index % 2 else .61
                        else:
                            estimator.confidence[MARKER] = .41 if index % 2 else .5
                    result = tracker.process(frame(), index, index * 33.,
                        initial_geometry=geometry() if index == 0 else None,
                        motion_h=None if index == 0 else np.eye(3))
                    self.assertEqual(bool(result.visible_mask[MARKER].all()), index >= 2)
                    if tracker._pixel_pending.lapse_ms is not None:
                        self.assertTrue(np.all(tracker._pixel_pending.lapse_ms[MARKER] <= 33.))

    def test_mature_evidence_dip_expires_without_new_strong_structure(self):
        for varying_field in ('structure', 'score'):
            with self.subTest(varying_field=varying_field):
                tracker, estimator, _ = self.make_tracker()
                self.set_structured_weak_marker(estimator)
                for index in range(3):
                    tracker.process(frame(), index, index * 33.,
                        initial_geometry=geometry() if index == 0 else None,
                        motion_h=None if index == 0 else np.eye(3))
                if varying_field == 'structure':
                    estimator.structural_support[MARKER] = .59
                else:
                    estimator.confidence[MARKER] = .41
                for offset in range(1, 8):
                    result = tracker.process(frame(), offset + 2, (offset + 2) * 33.,
                                             motion_h=np.eye(3))
                    self.assertEqual(bool(result.visible_mask[MARKER].all()), offset <= 3)
                self.assertFalse(tracker._pixel_pending.observations.any())
                self.assertIsNone(tracker._pixel_pending.lapse_ms)

    def test_occlusion_clears_lapse_before_subpixel_pending_interpolation(self):
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        for index in range(3):
            tracker.process(frame(), index, index * 33.,
                initial_geometry=geometry() if index == 0 else None,
                motion_h=None if index == 0 else np.eye(3))
        estimator.structural_support[MARKER] = .59
        occlusion = np.zeros(SHAPE, np.uint8)
        occlusion[30:34, 70:72] = 255
        tracker.process(frame(), 3, 99., motion_h=np.eye(3), occlusion_mask=occlusion)
        prior = tracker._pixel_pending
        self.assertFalse(prior.observations[occlusion != 0].any())
        self.assertFalse(prior.age_ms[occlusion != 0].any())
        self.assertFalse(prior.lapse_ms[occlusion != 0].any())
        np.testing.assert_array_equal(prior.lapse_ms[30:34, 72], 33.)
        saved_lapse = prior.lapse_ms.copy()
        motion = np.array([[1., 0., .5], [0., 1., 0.], [0., 0., 1.]])
        result = tracker.process(frame(), 4, 132., motion_h=motion)
        self.assertTrue(result.visible_mask[30:34, 72].all())
        # This sample contains half a surviving pixel and half an occluded
        # pixel. Occluded lapse must contribute zero to its normalized age.
        np.testing.assert_array_equal(tracker._pixel_pending.lapse_ms[30:34, 72], 66.)
        np.testing.assert_array_equal(prior.lapse_ms, saved_lapse)
        self.assertFalse(np.shares_memory(tracker._pixel_pending.lapse_ms, prior.lapse_ms))

    def test_zero_current_score_clears_confirmed_pixels_even_if_eligible_is_true(self):
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        for index in range(3):
            result = tracker.process(frame(), index, index * 33.,
                                     initial_geometry=geometry() if index == 0 else None,
                                     motion_h=None if index == 0 else np.eye(3))
        self.assertTrue(result.visible_mask[MARKER].all())
        estimator.confidence[:] = 0
        # Deliberately stale eligibility/structure cannot override a zero score.
        result = tracker.process(frame(), 3, 99., motion_h=np.eye(3))
        self.assertFalse(result.visible_mask.any())
        self.assertFalse(result.visible_confidence.any())
        self.assertFalse(tracker._pixel_pending.observations.any())
        self.assertFalse(tracker._pixel_weak_age.any())

    def test_low_quality_motion_never_accumulates_weak_structure(self):
        from white_line.pixel_temporal import fuse_confidence
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        evidence = estimator.compute(frame(), geometry())
        confidence = mask = weak_age = pending = None
        for index in range(5):
            confidence, mask, details, weak_age, pending = fuse_confidence(
                evidence, previous_confidence=confidence, previous_mask=mask,
                previous_weak_age=weak_age, previous_pending=pending, return_pending=True,
                motion_h=np.eye(3), motion_quality=.64)
            self.assertFalse(mask.any())
            self.assertFalse(pending.age_ms.any())
            self.assertTrue(np.all(pending.observations[MARKER] == 1))

    def test_pending_global_coordinates_and_late_failure_preserve_state(self):
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        estimator.roi = (10, 5, 110, 75)
        tracker.process(frame(), 0, 0., roi_bbox=estimator.roi, initial_geometry=geometry())
        estimator.roi = (30, 10, 130, 80)
        tracker.process(frame(), 1, 33., roi_bbox=estimator.roi, motion_h=np.eye(3))
        previous = tracker._pixel_pending
        ages = previous.age_ms.copy()
        counts = previous.observations.copy()
        with self.assertRaisesRegex(RuntimeError, 'frame commit failed'):
            tracker.process(frame().view(FailOnCopyFrame), 2, 66.,
                            roi_bbox=estimator.roi, motion_h=np.eye(3))
        self.assertIs(tracker._pixel_pending, previous)
        np.testing.assert_array_equal(previous.age_ms, ages)
        np.testing.assert_array_equal(previous.observations, counts)
        result = tracker.process(frame(), 2, 66., roi_bbox=estimator.roi, motion_h=np.eye(3))
        self.assertTrue(result.visible_mask[MARKER].all())
        self.assertFalse(np.shares_memory(tracker._pixel_pending.age_ms, previous.age_ms))
        self.assertFalse(np.shares_memory(tracker._pixel_pending.observations, previous.observations))

    def test_pending_subpixel_low_support_and_long_gap_cannot_confirm(self):
        from white_line.pixel_temporal import fuse_confidence
        tracker, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        estimator.structural_support[:] = 0
        estimator.structural_support[30:34, 70] = 1
        evidence = estimator.compute(frame(), geometry())
        first = fuse_confidence(evidence, return_pending=True)
        estimator.structural_support[30:34, 71] = 1
        evidence = estimator.compute(frame(), geometry())
        motion = np.array([[1., 0., .5], [0., 1., 0.], [0., 0., 1.]])
        second = fuse_confidence(evidence, previous_confidence=first[0], previous_mask=first[1],
                                 previous_pending=first[4], return_pending=True,
                                 motion_h=motion, dt_ms=33.)
        self.assertFalse(second[4].age_ms.any())
        # An otherwise exact registration cannot bridge a missing interval.
        gap = fuse_confidence(evidence, previous_confidence=first[0], previous_mask=first[1],
                              previous_pending=first[4], return_pending=True,
                              motion_h=np.eye(3), dt_ms=100.)
        self.assertFalse(gap[4].age_ms.any())
        self.assertFalse(gap[1].any())

    def test_pending_parameters_reject_disabled_safety_gates_and_nonfinite_values(self):
        from white_line.pixel_temporal import fuse_confidence
        _, estimator, _ = self.make_tracker()
        self.set_structured_weak_marker(estimator)
        evidence = estimator.compute(frame(), geometry())
        invalid = (
            ('pending_confirm_ms', 0.), ('pending_confirm_ms', float('nan')),
            ('pending_confirm_ms', float('inf')), ('pending_max_gap_ms', 0.),
            ('pending_max_gap_ms', float('inf')), ('pending_min_observations', 1),
            ('pending_min_observations', 256), ('pending_min_observations', 2.5),
            ('pending_min_motion_quality', 0.), ('pending_min_motion_quality', float('nan')),
            ('pending_min_coverage', 0.), ('pending_min_coverage', 1.1),
            ('pending_structure_threshold', 0.), ('pending_structure_threshold', float('nan')),
        )
        for name, value in invalid:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, 'Pending confirmation'):
                    fuse_confidence(evidence, **{name: value})
        for kwargs in ({'pixel_pending_confirm_ms': 0.},
                       {'pixel_pending_confirm_ms': float('nan')},
                       {'pixel_pending_min_motion_quality': 0.},
                       {'pixel_pending_min_motion_quality': float('nan')}):
            with self.subTest(tracker=kwargs):
                with self.assertRaises(ValueError):
                    self.make_tracker(**kwargs)


if __name__ == "__main__":
    unittest.main()
