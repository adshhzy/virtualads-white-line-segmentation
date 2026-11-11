import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.evaluation.test_full_line_runner import FakePipeline, frame
from experiments.evaluation.evaluate_refined import DEFAULT_METHODS, SessionAlgorithms, capture_events, run_dataset


class RefinedRunnerTests(unittest.TestCase):
    def test_primary_candidate_selects_worst_gt_checkpoint_and_runtime_is_explicit(self):
        class VariableFake(FakePipeline):
            def process(self, image, frame_id, timestamp, **kwargs):
                result = super().process(image, frame_id, timestamp, **kwargs)
                if (self.method == "profile_adaptive" and frame_id == 2) or (self.method == "hybrid_adaptive" and frame_id == 3):
                    result.regions[0].protection_alpha.fill(0)
                return result
        with TemporaryDirectory() as directory:
            report = run_dataset("primary", [frame(i, world=True, truth=True) for i in range(1,5)], directory,
                pipeline_factory=lambda method, **kwargs: VariableFake(method, kwargs.get("width_profile")),
                make_video=False, save_every=99)
            self.assertEqual(report["primary_method"], "profile_adaptive")
            cached = [row["frame_id"] for row in report["frames"] if "arrays" in row["artifacts"]]
            self.assertEqual(cached, [1,2,4])
            self.assertIn("largest primary-method GT intrusion", report["frames"][1]["selection_reasons"])
            for key in ("opencv_version", "numpy_version", "platform", "thread_environment", "numpy_blas_configured_threads"):
                self.assertIn(key, report["runtime"])

    def test_frozen_reference_estimates_one_profile_all_full_line_methods_load_it(self):
        created = []
        def factory(method, **kwargs):
            pipeline = FakePipeline(method, kwargs.get("width_profile"))
            created.append((method, kwargs, pipeline))
            return pipeline
        runner = SessionAlgorithms(pipeline_factory=factory)
        warmup = runner.prepare(frame(0, "warmup", world=True, truth=True))
        self.assertIn("shared_width_calibration", warmup)
        runner.prepare(frame(1, world=True, truth=True))
        loaded = [entry for entry in created if entry[1].get("width_profile") is not None]
        self.assertEqual({entry[0] for entry in loaded}, set(DEFAULT_METHODS) - {"protection_v1"})
        self.assertTrue(all(entry[1]["width_profile"] is loaded[0][1]["width_profile"] for entry in loaded))
        self.assertEqual(runner.profiles["fixture"]["warmup_frames"], 1)

    def test_capture_requires_consecutive_good_gt_frames_and_records_confirmation(self):
        rows = []
        for index, error in enumerate([2., .3, 1.2, .4, .2, .1]):
            rows.append({"index": index, "scene_id": "test", "phase": "live", "failed": False,
                "frames_after_cut": index, "has_pixel_truth": True, "timestamp_ms": index * 40.,
                "methods": {"test": {"regions": [{"region_id": "center_midline", "bbox": [0,0,10,10],
                    "geometry_truth": {"normal_endpoint_mae_px": error, "angle_error_degrees": .1}}]}}})
        event = capture_events(rows, "test")[0]
        self.assertTrue(event["captured"])
        self.assertEqual(event["first_stable_delay_ms"], 120.)
        self.assertEqual(event["confirmation_delay_ms"], 200.)
        for row in rows:
            row["has_pixel_truth"] = False
        self.assertEqual(capture_events(rows, "test"), [])

    def test_sparse_exact_composite_hash_audit_and_no_warmup_score(self):
        def factory(method, **kwargs):
            return FakePipeline(method, kwargs.get("width_profile"))
        with TemporaryDirectory() as directory:
            report = run_dataset("fixture", [frame(0,"warmup",world=True,truth=True),
                frame(1,world=True,truth=True), frame(2,world=True,truth=True), frame(3,world=True,truth=True)],
                directory, pipeline_factory=factory, make_video=False, save_every=99)
            self.assertEqual(report["summary"]["failed_frames"], 0)
            self.assertEqual(report["summary"]["warmup_frames"], 1)
            self.assertEqual(report["summary"]["live_frames"], 3)
            self.assertEqual(report["summary"]["cached_frames"], 2)
            from scripts.audits.audit_refined_artifacts import audit
            checked = audit(directory)
            self.assertEqual(checked["cached_pixel_frames_verified"], 2)
            self.assertEqual(checked["frozen_files_verified"]["full_line_v1"], 22)
            self.assertEqual(checked["fixed_width_invariants_verified"], 12)
            row = report["frames"][1]
            import numpy as np
            with np.load(Path(directory) / row["artifacts"]["arrays"]) as source:
                self.assertFalse(any(key.startswith(("composite__", "effective__")) for key in source))
            report["frames"][1]["methods"]["hybrid_adaptive"]["composite_sha256"] = "0" * 64
            (Path(directory) / "report.json").write_text(json.dumps(report), encoding="utf-8")
            (Path(directory) / "frames/00001/result.json").write_text(json.dumps(report["frames"][1]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pixel SHA"):
                audit(directory)

    def test_no_ground_truth_means_no_accuracy_or_capture_events(self):
        with TemporaryDirectory() as directory:
            report = run_dataset("photo", [frame(kind="original_roi")], directory,
                pipeline_factory=lambda method, **kwargs: FakePipeline(method), make_video=False)
            for values in report["summary"]["methods"].values():
                self.assertIsNone(values["ground_truth"])
                self.assertEqual(values["capture_events"], [])


if __name__ == "__main__":
    unittest.main()
