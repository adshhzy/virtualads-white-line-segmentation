"""Protection evaluation must not confuse original-pixel retention with paint GT."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from experiments.evaluation.evaluate_protection import (
    METHODS, ReplaySample, aligned_geometry_metrics, aligned_output_metrics,
    motion_provenance, protection_metrics, run_dataset,
)
from white_line.observations import LineGeometry
from white_line.protection_compositing import composite_ad


class FakePipeline:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def process_projected(self, image, frame_id, timestamp_ms, **kwargs):
        self.calls.append((image.copy(), frame_id, timestamp_ms, kwargs))
        if frame_id == self.fail_on:
            raise ValueError("deliberate invalid fixture")
        bbox = (10, 5, 50, 35)
        geometry = LineGeometry([15., 20.], [45., 20.], 3., 3.)
        visible = np.zeros((30, 40), np.uint8)
        visible[14:17, 5:36] = 255
        raw = visible.astype(np.float32) / 255
        raw[13, 5:36] = .25
        stable = raw.copy()
        regions = [SimpleNamespace(region_id="center_midline", bbox=bbox, status="visible", geometry=geometry,
            projected_endpoints=np.stack([geometry.p0, geometry.p1]), visible_mask=visible,
            protection_alpha=stable, raw_protection_alpha=raw,
            protection_geometry=geometry, raw_protection_geometry=geometry,
            diagnostics={"fixture": True}, timings_ms={"total": .2})]
        for name in ("left_penalty_front", "right_penalty_front"):
            regions.append(SimpleNamespace(region_id=name, bbox=None, status="out_of_frame", geometry=None,
                projected_endpoints=None, protection_alpha=None, raw_protection_alpha=None,
                protection_geometry=None, raw_protection_geometry=None, diagnostics={}, timings_ms={}))
        return SimpleNamespace(regions=regions, timings_ms={"visible_total": .1, "protection_extra": .1, "total": .2}, diagnostics={})


def sample(index=0, *, ground_truth=False):
    image = np.zeros((60, 100, 3), np.uint8)
    image[:] = (30, 100, 35)
    image[19:22, 15:46] = (225, 230, 228)
    result = ReplaySample(image, "test_scene", index, index * 40.,
                          priors={"center_midline": {"endpoints": [[15., 20.], [45., 20.]], "widths": [3., 3.]}},
                          motion_h=np.eye(3) if index else None)
    if ground_truth:
        result.paint_gt = np.zeros(image.shape[:2], np.float32)
        result.paint_gt[19:22, 15:46] = 1.
        result.trench_gt = result.paint_gt.copy()
    return result


class ProtectionRunnerTests(unittest.TestCase):
    def test_real_calibration_alignment_is_not_independent_motion_truth(self):
        real = motion_provenance([{"input_mode": "world_to_image", "metadata": {}}])
        self.assertFalse(real["independent_of_projection_prior"])
        self.assertIn("same_supplied_calibration_H", real["source"])
        generated = motion_provenance([{"input_mode": "projected_priors", "metadata": {"kind": "synthetic"}}])
        self.assertTrue(generated["independent_of_projection_prior"])
        unknown = motion_provenance([{"input_mode": "projected_priors", "metadata": {}}])
        self.assertIsNone(unknown["independent_of_projection_prior"])

    def test_excess_width_is_measured_outside_footprint_even_when_paint_is_protected(self):
        shape = (5, 7)
        image = np.full((*shape, 3), 60, np.uint8)
        ad = np.full_like(image, 200)
        weight = np.ones(shape, np.float32)
        footprint = np.zeros(shape, np.float32)
        footprint[2, 1:6] = 1.
        wide = footprint.copy()
        wide[1:4, 1:6] = 1.
        frame = SimpleNamespace(valid_mask=None, paint_gt=footprint, trench_gt=footprint,
                                missing_paint_gt=None, foreground_gt=None, pale_soil_gt=None)
        scores = []
        for alpha in (footprint, wide):
            composite, effective = composite_ad(image, ad, weight, alpha)
            scores.append(protection_metrics(alpha, effective, weight, image, composite, frame)["ground_truth"])
        self.assertEqual(scores[0]["paint_intrusion_ratio"], 0.)
        self.assertEqual(scores[1]["paint_intrusion_ratio"], 0.)
        self.assertEqual(scores[0]["outside_expected_footprint_equivalent_blocked_pixels"], 0.)
        self.assertEqual(scores[1]["outside_expected_footprint_equivalent_blocked_pixels"], 10.)
        self.assertAlmostEqual(scores[1]["outside_expected_footprint_blocked_ratio"], 10. / 30.)
        self.assertEqual(scores[1]["total_nonpaint_equivalent_blocked_pixels"], 10.)

    def test_unpainted_gap_protection_is_cost_not_recovered_white_paint(self):
        shape = (3, 6)
        image = np.full((*shape, 3), 60, np.uint8)
        ad = np.full_like(image, 200)
        ad_alpha = np.ones(shape, np.float32)
        paint = np.zeros(shape, np.float32)
        paint[1, :3] = 1.
        trench = np.zeros(shape, np.uint8)
        trench[1, :] = 255
        missing = trench.copy()
        missing[1, :3] = 0
        frame = SimpleNamespace(valid_mask=None, paint_gt=paint, trench_gt=trench,
                                missing_paint_gt=missing, foreground_gt=None, pale_soil_gt=None)
        visible = paint.copy()
        band = (trench != 0).astype(np.float32)
        scores = []
        for alpha in (visible, band):
            composite, effective = composite_ad(image, ad, ad_alpha, alpha)
            scores.append(protection_metrics(alpha, effective, ad_alpha, image, composite, frame)["ground_truth"])
        self.assertEqual(scores[0]["paint_intrusion_ratio"], 0.)
        self.assertEqual(scores[1]["paint_intrusion_ratio"], 0.)
        self.assertEqual(scores[0]["missing_paint_blocked_ratio"], 0.)
        self.assertEqual(scores[1]["missing_paint_blocked_ratio"], 1.)
        frame.paint_gt = None
        self.assertIsNone(protection_metrics(band, np.zeros(shape), ad_alpha, image, image, frame)["ground_truth"])

    def test_aligned_alpha_reports_camera_motion_as_zero_and_missing_as_unscored(self):
        h, w = 30, 50
        alpha = np.zeros((h, w), np.float32)
        alpha[8:12, 10:30] = 1.
        original = np.full((h, w, 3), 70, np.uint8)
        composite = original.copy()
        composite[alpha == 0] = 180
        previous = {"alpha": alpha, "ad_alpha": np.ones_like(alpha), "valid": np.ones_like(alpha),
                    "original": original, "composite": composite}
        matrix = np.array([[1., 0., 4.], [0., 1., 2.], [0., 0., 1.]])
        current = {key: cv2.warpPerspective(value, matrix, (w, h)) for key, value in previous.items()}
        result = aligned_output_metrics(previous, current, matrix)
        self.assertTrue(result["available"])
        self.assertEqual(result["alpha_l1_over_union_mass"], 0.)
        self.assertEqual(result["composite_mae_in_ad_overlap"], 0.)
        current["alpha"] = np.zeros_like(alpha)
        missing = aligned_output_metrics(previous, current, matrix)
        self.assertTrue(missing["missing_output"])
        self.assertIsNone(missing["alpha_l1_over_union_mass"])

    def test_geometry_width_metric_removes_camera_zoom(self):
        geometry = LineGeometry([10., 12.], [40., 18.], 2., 4.)
        matrix = np.array([[1.2, 0., 3.], [0., 1.2, -1.], [0., 0., 1.]])
        transformed = geometry.transformed(matrix)
        metrics = aligned_geometry_metrics(geometry.to_dict(), transformed.to_dict(), matrix)
        self.assertTrue(metrics["available"])
        self.assertAlmostEqual(metrics["normal_endpoint_mae_px"], 0.)
        self.assertAlmostEqual(metrics["width_endpoint_mae_px"], 0.)

    def test_same_prior_actual_composites_and_truth_provenance_are_saved(self):
        with TemporaryDirectory() as folder:
            pipeline = FakePipeline()
            samples = [sample(0), sample(1)]
            with patch("experiments.evaluation.evaluate_protection._source_hashes", return_value={"fixture": "stable"}):
                report = run_dataset("photo_fixture", samples, folder, pipeline_factory=lambda: pipeline, make_video=False)
            self.assertEqual(report["summary"]["failed_frames"], 0)
            self.assertEqual(len(pipeline.calls), 2)
            self.assertEqual(pipeline.calls[1][3]["priors"], samples[1].priors)
            self.assertEqual(tuple(report["methods"]), METHODS)
            for row in report["frames"]:
                self.assertFalse(row["has_pixel_truth"])
                self.assertEqual(row["decoded_bgr_sha256"], hashlib.sha256(samples[row["index"]].image.tobytes()).hexdigest())
                with np.load(Path(folder) / row["artifacts"]["arrays"], allow_pickle=False) as arrays:
                    for method in METHODS:
                        self.assertIsNone(row["methods"][method]["metrics"]["ground_truth"])
                        expected, effective = composite_ad(samples[row["index"]].image, arrays["ad_bgr"], arrays["ad_alpha"],
                                                            arrays["alpha__" + method], arrays["foreground_alpha"])
                        np.testing.assert_array_equal(expected, arrays["composite__" + method])
                        np.testing.assert_array_equal(effective, arrays["effective__" + method])
            self.assertTrue((Path(folder) / "timings.csv").is_file())

    def test_pipeline_failure_is_counted_and_next_frame_is_cut(self):
        with TemporaryDirectory() as folder:
            pipeline = FakePipeline(fail_on=1)
            with patch("experiments.evaluation.evaluate_protection._source_hashes", return_value={"fixture": "stable"}):
                report = run_dataset("failure_fixture", [sample(0), sample(1), sample(2)], folder,
                                     pipeline_factory=lambda: pipeline, make_video=False)
            self.assertEqual(report["summary"]["failed_frames"], 1)
            self.assertEqual(report["summary"]["successful_frames"], 2)
            self.assertEqual(report["frames"][1]["error_type"], "ValueError")
            self.assertTrue(pipeline.calls[2][3]["force_cut"])
            self.assertFalse(report["frames"][2]["methods"]["stable_protection"]["temporal"]["available"])


if __name__ == "__main__":
    unittest.main()
