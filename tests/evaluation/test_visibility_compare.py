"""Visibility scoring contracts; uses stubs rather than the tracking algorithms."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import cv2

from experiments.benchmarks.benchmark import _write_image
from experiments.evaluation.evaluate_visibility import (aligned_mask_change, evaluate_visibility, visibility_metrics,
                                          along_line_metrics, _make_tracker, _verify_frozen_snapshot,
                                          FROZEN_ROOT, FROZEN_SOFT_ROOT, FROZEN_WEAK_ROOT, METHODS,
                                          _visibility_source_hashes, _geometry)
from white_line.observations import LineGeometry
from experiments.scenes.weak_visibility_scene import generate_weak_sequence


class VisibilityComparisonTests(unittest.TestCase):
    def test_frozen_sources_verified_and_six_methods_have_independent_baselines(self):
        for root in (FROZEN_ROOT, FROZEN_SOFT_ROOT, FROZEN_WEAK_ROOT):
            self.assertIn("sha256", _verify_frozen_snapshot(root))
        self.assertEqual(len(METHODS), 6)
        self.assertIn("baselines.stage12", type(_make_tracker("frozen_stage12")).__module__)
        self.assertIn("baselines.soft_v2", type(_make_tracker("frozen_soft_v2")).__module__)
        self.assertIn("baselines.weak_v3", type(_make_tracker("frozen_weak_v3")).__module__)
        self.assertEqual(type(_make_tracker("new_soft")).__module__, "white_line.tracker")
        self.assertEqual(len({type(_make_tracker(method)) for method in METHODS}), 4)
        self.assertEqual(_make_tracker("new_soft").visibility_estimator.background_mode, "v3")
        self.assertEqual(_make_tracker("new_soft_spatial").visibility_estimator.background_mode, "v3")
        self.assertEqual(_make_tracker("new_robust").visibility_estimator.background_mode, "robust_weak")
        geometry = _geometry(dict(p0=[1, 0], p1=[1, 10], width0=2, width1=2), "frozen_weak_v3")
        self.assertEqual(type(geometry).__module__, "white_line.baselines.weak_v3.observations")

    def test_frozen_v3_has_source_identity_and_matches_seven_release_masks_exactly(self):
        snapshot = _verify_frozen_snapshot(FROZEN_WEAK_ROOT)
        self.assertEqual(snapshot["source_git_tag"], "weak-line-v3")
        self.assertEqual(snapshot["source_git_commit"], "a878b69182c8a82303a67b3a1b42d23668edbe31")
        root = Path(__file__).resolve().parents[2]
        review = root / "outputs/visibility_weak_v3_release/review"
        records = json.loads((review / "review.json").read_text(encoding="utf-8"))["images"]
        self.assertEqual(len(records), 7)
        previous_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        try:
            for record in records:
                with self.subTest(image=record["source_name"]):
                    image = cv2.imdecode(np.frombuffer((review / record["copies"]["image"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                    expected = cv2.imdecode(np.frombuffer((review / record["copies"]["new_soft"]).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
                    cv2.setRNGSeed(20261024)
                    actual = _make_tracker("frozen_weak_v3").process(image, record["frame_id"], 0.).visible_mask
                    np.testing.assert_array_equal(actual, expected)
                    for method in ("new_soft", "new_soft_spatial"):
                        cv2.setRNGSeed(20261024)
                        default = _make_tracker(method).process(image, record["frame_id"], 0.).visible_mask
                        np.testing.assert_array_equal(default, expected)
        finally:
            cv2.setNumThreads(previous_threads)

    def test_source_hashes_cover_baseline_implementations_and_all_evaluation_entrypoints(self):
        hashes = _visibility_source_hashes()
        for root in (FROZEN_ROOT, FROZEN_SOFT_ROOT, FROZEN_WEAK_ROOT):
            for relative in ("SNAPSHOT.json", "config.json", "tracker.py", "soft_visibility.py", "pixel_temporal.py"):
                if (root / relative).is_file():
                    key = (root / relative).relative_to(Path(__file__).resolve().parents[2]).as_posix()
                    self.assertEqual(len(hashes[key]), 64)
        for path in ("scripts/evaluation/run_visibility_compare.py", "scripts/evaluation/run_visibility_stress.py", "scripts/evaluation/run_weak_holdout.py", "scripts/visualization/render_visibility_focus.py"):
            self.assertEqual(len(hashes[path]), 64)
        for path in (Path(__file__).resolve().parents[2] / "configs").rglob("*.json"):
            self.assertEqual(len(hashes[path.relative_to(Path(__file__).resolve().parents[2]).as_posix()]), 64)

    def test_along_line_true_holes_reset_missed_runs(self):
        geometry = LineGeometry([8, 0], [8, 15], 3, 3)
        truth = np.zeros((16, 20), np.uint8)
        truth[:, 7:10] = 255
        truth[6:10] = 0
        predicted = truth.copy()
        predicted[4:6] = 0
        predicted[10:13] = 0
        result = along_line_metrics(predicted, geometry, truth=truth)
        self.assertEqual(result["gt_along_support_bins"], 12)
        self.assertEqual(result["gt_along_covered_bins"], 7)
        self.assertEqual(result["gt_along_gap_runs"], 2)
        self.assertEqual(result["gt_along_longest_gap_px"], 3)
        perfect = along_line_metrics(truth, geometry, truth=truth)
        self.assertEqual(perfect["gt_along_gap_runs"], 0)

    def test_along_line_requires_half_true_cross_section_but_unlabeled_is_descriptive(self):
        geometry = LineGeometry([8, 0], [8, 15], 3, 3)
        truth = np.zeros((16, 20), np.uint8)
        truth[:, 7:10] = 255
        predicted = np.zeros_like(truth)
        predicted[:, 8] = 255
        self.assertEqual(along_line_metrics(predicted, geometry, truth=truth)["gt_along_coverage_fraction"], 0)
        described = along_line_metrics(predicted, geometry, geometry_band=truth)
        self.assertEqual(described["output_along_coverage_fraction"], 1)
        self.assertFalse(any(key.startswith("gt_") for key in described))
        self.assertIsNone(along_line_metrics(predicted, None, geometry_band=truth)["output_along_coverage_fraction"])

    def test_weak_scene_labels_include_real_gaps_and_exclude_occluder(self):
        sequence = generate_weak_sequence(8)
        for frame in sequence:
            self.assertEqual(frame.visible_mask.dtype, np.uint8)
            self.assertFalse(np.any((frame.visible_mask != 0) & (frame.occlusion_mask != 0)))
            self.assertTrue(np.any(frame.visible_mask))
        first = sequence[0]
        self.assertFalse(np.any(first.visible_mask[int(192 * .25):int(192 * .30)]))
        self.assertTrue(any(np.any(frame.occlusion_mask) for frame in sequence))

    def test_empty_masks_are_not_rewarded_and_missing_visible_output_is_counted(self):
        empty = np.zeros((16, 20), np.uint8)
        visible = empty.copy()
        visible[3:13, 4] = 255
        metrics = visibility_metrics(empty, empty)
        self.assertIsNone(metrics["visible_iou"])
        self.assertIsNone(metrics["visible_precision"])
        self.assertIsNone(metrics["visible_recall"])
        missing = visibility_metrics(empty, visible)
        self.assertEqual(missing["visible_recall"], 0.)
        self.assertTrue(missing["missing_visible_output"])
        self.assertEqual(missing["visible_fn"], 10)
        false_positive = visibility_metrics(visible, empty)
        self.assertEqual(false_positive["visible_fp"], 10)
        self.assertEqual(false_positive["visible_iou"], 0.)

    def test_output_dropout_is_not_reported_as_zero_temporal_change(self):
        previous = np.zeros((16, 20), np.uint8)
        previous[3:13, 4] = 255
        support = np.full_like(previous, 255)
        result = aligned_mask_change(previous, np.zeros_like(previous), np.eye(3), support, support)
        self.assertTrue(result["aligned_pair_eligible"])
        self.assertTrue(result["aligned_pair_output_missing"])
        self.assertIsNone(result["aligned_changed_fraction"])
        self.assertIsNone(result["aligned_xor_over_union"])

    def test_known_transform_maps_previous_into_current_coordinates(self):
        previous = np.zeros((16, 20), np.uint8)
        current = np.zeros_like(previous)
        previous[3:13, 4] = 255
        current[3:13, 7] = 255
        support = np.full_like(previous, 255)
        forward = np.array([[1., 0., 3.], [0., 1., 0.], [0., 0., 1.]])
        aligned = aligned_mask_change(previous, current, forward, support, support)
        reversed_direction = aligned_mask_change(previous, current, np.linalg.inv(forward), support, support)
        self.assertEqual(aligned["aligned_xor_over_union"], 0.)
        self.assertEqual(aligned["aligned_changed_fraction"], 0.)
        self.assertEqual(reversed_direction["aligned_xor_over_union"], 1.)

    def test_original_and_derived_photos_have_no_pixel_quality_metrics(self):
        class StubTracker:
            def process(self, image, frame_id, timestamp_ms, **kwargs):
                mask = np.zeros(image.shape[:2], np.uint8)
                return SimpleNamespace(geometry=None, geometry_band=mask, visible_mask=mask,
                                       status="LOST", measured=False, motion={}, timings_ms={"visibility": 0.},
                                       reason="stub", reset_reason="", visibility_status="unknown")

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "images" / "sample.jpg"
            _write_image(source, np.full((64, 80, 3), (30, 110, 40), np.uint8))
            with patch("experiments.evaluation.evaluate_visibility._make_tracker", side_effect=lambda method: StubTracker()), redirect_stdout(StringIO()):
                report = evaluate_visibility(root / "output", input_path=source, suites=("static", "derived"),
                                             frames=8, make_video=False)
            self.assertEqual(len(report["runs"]), 2)
            for run in report["runs"].values():
                for summary in run["summary"].values():
                    self.assertIsNone(summary["synthetic_gt_metrics"])
                    self.assertNotIn("accuracy", summary)
                    self.assertEqual(summary["output_frame_coverage"], 0.)
                    self.assertEqual(summary["along_line"]["gt_along_coverage_fraction"]["count"], 0)
                self.assertEqual(tuple(run["summary"]), METHODS)
            self.assertTrue((root / "output" / "index.html").is_file())
            self.assertEqual(report["frozen_weak_v3_baseline"]["source_git_tag"], "weak-line-v3")
            self.assertEqual(report["settings"]["method_order"], list(METHODS))
            for run in report["runs"].values():
                self.assertEqual(set(run["methods"]), set(METHODS))
            for path in ("white_line/soft_visibility.py", "white_line/pixel_temporal.py",
                         "white_line/tracker.py", "experiments/evaluation/evaluate_visibility.py",
                         "scripts/evaluation/run_visibility_compare.py", "scripts/evaluation/run_visibility_stress.py"):
                self.assertEqual(len(report["source_sha256"][path]), 64)

    def test_existing_output_is_rejected_before_processing_or_overwrite(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            sentinel = output / "keep.txt"
            sentinel.write_text("keep evidence", encoding="utf-8")
            with patch("experiments.evaluation.evaluate_visibility._make_tracker") as factory:
                with self.assertRaises(FileExistsError):
                    evaluate_visibility(output)
                factory.assert_not_called()
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep evidence")
            self.assertEqual(list(output.iterdir()), [sentinel])

    def test_source_change_during_run_prevents_final_report(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sample.png"
            _write_image(source, np.full((64, 80, 3), (30, 110, 40), np.uint8))
            with patch("experiments.evaluation.evaluate_visibility._visibility_source_hashes",
                       side_effect=[{"algorithm.py": "before"}, {"algorithm.py": "after"}]), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Source changed during evaluation"):
                    evaluate_visibility(root / "out", input_path=source, suites=("static",), make_video=False)
            self.assertFalse((root / "out" / "report.json").exists())


if __name__ == "__main__":
    unittest.main()
