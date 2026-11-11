"""Stage-one contract, geometry, and diagnostic-isolation regression tests."""

import hashlib
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from white_line.baseline import BaselineDetector
from white_line.fixed import FixedDetector, LSD_REFINEMENTS
from white_line.integration import get_center_vertical_white_line_mask_v3
from white_line.profiling import profile_detector


ROOT = Path(__file__).resolve().parents[2]


class RecordingLSD:
    def __init__(self, lines=None):
        self.lines = lines
        self.shapes = []

    def detect(self, gray):
        self.shapes.append(gray.shape)
        return self.lines, None, None, None


class FixedTests(unittest.TestCase):
    def test_original_source_hashes_unchanged(self):
        provenance = json.loads((ROOT / "docs/provenance.json").read_text(encoding="utf-8"))
        for item in provenance["artifacts"]:
            if item["path"].startswith("white_line/legacy/"):
                self.assertEqual(hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest(),
                                 item["sha256"])

    def test_upscale_switch_changes_actual_detection_resolution(self):
        image = np.zeros((30, 40, 3), np.uint8)
        for enabled, expected in ((False, (30, 40)), (True, (120, 160))):
            detector = FixedDetector(use_upscale=enabled, use_hough_fallback=False)
            backend = RecordingLSD()
            detector._detector.line_segment_detector = backend
            mask = detector.detect(image)
            self.assertEqual(backend.shapes, [expected])
            self.assertEqual(mask.shape, image.shape[:2])
            self.assertFalse(mask.any())

    def test_endpoint_bounds_are_symmetric_and_nonfinite_segments_rejected(self):
        core = FixedDetector(min_seg_length=1)._detector
        mask = np.full((20, 20), 255, np.uint8)
        hsv = np.full((20, 20, 3), (50, 40, 220), np.uint8)
        lines = np.array([[0, 5, 18, 5], [2, 2, 18, 18], [19, 5, 2, 5],
                          [2, 5, -1, 5], [5, 19, 5, 2], [5, 2, 5, -1],
                          [np.nan, 0, 10, 10]], np.float32)
        expected = lines[:2]
        actual = core._filter_segments(lines, mask, hsv, 150)
        reversed_lines = lines[:, [2, 3, 0, 1]]
        reverse_result = core._filter_segments(reversed_lines, mask, hsv, 150)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(reverse_result[:, [2, 3, 0, 1]], expected)

    def test_field_and_gray_preprocessing_preserve_original_values(self):
        original = BaselineDetector()._detector
        fixed = FixedDetector()._detector
        image = np.random.default_rng(7).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        np.testing.assert_array_equal(fixed._soccer_field_segmentation(image),
                                      original._soccer_field_segmentation(image))
        np.testing.assert_array_equal(fixed._preprocess_gray(image), original._preprocess_gray(image))
        clahe = fixed._clahe
        fixed._preprocess_gray(image)
        self.assertIs(fixed._clahe, clahe)

    def test_refinement_is_explicit_and_hough_default_is_enabled(self):
        self.assertEqual(FixedDetector()._detector.lsd_refine, "STD")
        self.assertTrue(FixedDetector()._detector.use_hough_fallback)
        for name, value in LSD_REFINEMENTS.items():
            self.assertEqual(FixedDetector(lsd_refine=name)._detector.lsd_refine, name)
            self.assertEqual(FixedDetector(lsd_refine=value)._detector.lsd_refine, name)
        for invalid in ("FAST", -1, True):
            with self.assertRaises(ValueError):
                FixedDetector(lsd_refine=invalid)

    def test_column_fallback_smooths_across_width(self):
        hsv = np.zeros((100, 61, 3), np.uint8)
        # Single full-height spike survives the legacy no-op but should not pass
        # the 15% threshold after smoothing across the 21-column kernel.
        hsv[:, 30, 2] = 255
        field = np.full((100, 61), 255, np.uint8)
        self.assertIsNone(FixedDetector()._detector._vertical_band_fallback(hsv, field, 150))
        self.assertIsNotNone(BaselineDetector()._detector._vertical_band_fallback(hsv, field, 150))

    def test_split_profile_preserves_output_and_restores_instance(self):
        image = np.full((128, 128, 3), (30, 120, 30), np.uint8)
        image[:, 59:70] = 230
        lines = np.array([[61, 10, 61, 110], [67, 10, 67, 110]], np.float32)
        cv_lsd, cv_hough = cv2.createLineSegmentDetector, cv2.HoughLinesP
        for detector in (BaselineDetector(use_hough_fallback=False),
                         FixedDetector(use_hough_fallback=False)):
            native = RecordingLSD(lines)
            core = detector._detector
            core.line_segment_detector = native
            expected = detector.detect(image)
            actual, stages = profile_detector(detector, image)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(stages["native_lsd"]["calls"], 1)
            self.assertEqual(stages["segment_filter"]["calls"], 1)
            self.assertEqual(stages["lsd_dispatch"]["calls"], 1)
            self.assertIs(core.line_segment_detector, native)
            self.assertNotIn("_filter_segments", core.__dict__)
            with self.assertRaises(ValueError):
                profile_detector(detector, None)
            self.assertIs(core.line_segment_detector, native)
            self.assertNotIn("_white_line_profile_active", core.__dict__)
        self.assertIs(cv2.createLineSegmentDetector, cv_lsd)
        self.assertIs(cv2.HoughLinesP, cv_hough)

    def test_near_axis_line_clipping_returns_only_two_in_bounds_points(self):
        core = FixedDetector()._detector
        for direction in (np.array((1e-7, 1.0)), np.array((1.0, 1e-7))):
            points = core._sample_line_to_border(
                (100, 200), np.array((50.0, 50.0)), np.array((51.0, 51.0)), direction)
            self.assertEqual(points.shape, (2, 2))
            self.assertTrue(np.all(points >= 0))
            self.assertTrue(np.all(points <= (199, 99)))
            mask = core._build_band_mask((100, 200), points, 3)
            self.assertTrue(mask.any())
            self.assertTrue(set(np.unique(mask)).issubset({0, 255}))

    def test_integration_clips_to_real_frame_and_preserves_255(self):
        class FilledDetector:
            def __init__(self):
                self.shapes = []

            def detect(self, roi):
                self.shapes.append(roi.shape)
                return np.full(roi.shape[:2], 255, np.uint8)

        detector = FilledDetector()
        frame = np.zeros((120, 240, 3), np.uint8)
        intrinsic = np.array([[10, 0, 220], [0, 10, 60], [0, 0, 1]], float)
        extrinsic = np.eye(4)
        extrinsic[2, 3] = 1
        segments = [[[0, -10, 0], [0, 10, 0]]]
        results = get_center_vertical_white_line_mask_v3(
            frame, intrinsic, extrinsic, detector, line_segments_world=segments)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["bbox"], [170, 0, 240, 120])
        self.assertEqual(results[0]["mask"].shape, (120, 70))
        self.assertTrue(np.all(results[0]["mask"] == 255))
        self.assertEqual(detector.shapes, [(120, 70, 3)])

    def test_integration_rejects_bad_calibration_and_skips_invalid_projections(self):
        class NoCallDetector:
            def detect(self, image):
                raise AssertionError("Invalid projection must not invoke the detector")

        frame = np.zeros((20, 30, 3), np.uint8)
        intrinsic = np.eye(3)
        extrinsic = np.eye(4)
        segments = [[[0, 0, -1], [0, 1, -1]], [[np.nan, 0, 1], [0, 1, 1]],
                    [[1000, 1000, 1], [1000, 1001, 1]], [[0, 0, 0], [0, 1, 0]]]
        self.assertEqual(get_center_vertical_white_line_mask_v3(
            frame, intrinsic, extrinsic, NoCallDetector(), line_segments_world=segments), [])
        intrinsic[0, 0] = np.nan
        with self.assertRaises(ValueError):
            get_center_vertical_white_line_mask_v3(frame, intrinsic, extrinsic, NoCallDetector())


if __name__ == "__main__":
    unittest.main()
