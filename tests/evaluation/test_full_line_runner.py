"""The comparison must separate warmup, inference inputs and evaluation truth."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.evaluation.evaluate_full_line import (METHODS, algorithm_call, compose_result,
                                         geometry_changes, run_dataset)
from experiments.scenes.full_line_scenes import FullLineFrame
from white_line.observations import LineGeometry


class FakePipeline:
    def __init__(self, method, profile=None, *, wrong_width=False):
        self.method, self.profile, self.wrong_width = method, profile, wrong_width
        self.calls = []

    def observe_warmup(self, image, frame_id, timestamp, **kwargs):
        self.calls.append(("warmup", frame_id, kwargs))
        return {"fixture": True, "frame_id": frame_id}

    def freeze_widths(self, fallback_widths):
        self.profile = {"widths_world": {"center_midline": .12}, "widths_m": {"center_midline": .12},
                        "records": {"center_midline": {"source": "estimated"}}}
        return self.profile

    def process(self, image, frame_id, timestamp, **kwargs):
        self.calls.append(("process", frame_id, kwargs))
        return self.result()

    def process_projected(self, image, frame_id, timestamp, **kwargs):
        self.calls.append(("projected", frame_id, kwargs))
        return self.result()

    def result(self):
        width = 4. if self.wrong_width else 3.
        geometry = LineGeometry([15., 20.], [45., 20.], width, width)
        raw = LineGeometry([15., 20.], [45., 20.], 3., 3.)
        alpha = np.zeros((30, 40), np.float32)
        alpha[14:17, 5:36] = 1.
        alpha[13, 5:36] = .25
        region = SimpleNamespace(region_id="center_midline", bbox=(10, 5, 50, 35), status="visible",
            geometry=geometry, protection_geometry=geometry, raw_protection_geometry=raw,
            protection_alpha=alpha, projected_endpoints=np.stack([raw.p0, raw.p1]),
            diagnostics={"protection": {"projected_widths_px": [3., 3.], "output_widths_px": [width, width]}}, timings_ms={})
        regions = [region]
        for name in ("left_penalty_front", "right_penalty_front"):
            regions.append(SimpleNamespace(region_id=name, bbox=None, status="out_of_frame", geometry=None,
                protection_geometry=None, raw_protection_geometry=None, protection_alpha=None,
                projected_endpoints=None, diagnostics={}, timings_ms={}))
        return SimpleNamespace(regions=regions, diagnostics={"fixture": True}, timings_ms={"total": .1})


def frame(index=0, phase="live", *, world=False, kind="synthetic", truth=False):
    image = np.full((60, 100, 3), [30, 100, 35], np.uint8)
    image[19:22, 15:46] = [225, 230, 228]
    priors = {"center_midline": {"endpoints": [[15., 20.], [45., 20.]], "widths": [3., 3.]}}
    value = FullLineFrame(image, "fixture", index, index * 40., phase,
        np.eye(3) if world else None, np.zeros((3, 2, 2)) if world else None,
        np.zeros((3, 2, 2)) if world else None, np.eye(3) if index else None, False,
        np.zeros((60, 100), np.uint8), np.ones((60, 100), np.float32),
        priors=priors, parent_priors=deepcopy(priors), metadata={"kind": kind, "width_session_id": "fixture"})
    if truth:
        value.paint_gt = np.zeros((60, 100), np.float32)
        value.paint_gt[19:22, 15:46] = 1.
        value.trench_gt = value.paint_gt.copy()
        value.metadata["truth"] = {"child_endpoints_px": [[[15., 20.], [45., 20.]]] * 3,
                                    "child_widths_px": [[3., 3.]] * 3, "physical_width_m": .12}
    return value


class FullLineRunnerTests(unittest.TestCase):
    def test_execution_source_snapshot_is_hash_checked_not_an_audit_bypass(self):
        from scripts.audits.audit_full_line_artifacts import execution_source_root
        with TemporaryDirectory() as directory:
            base = Path(directory)
            workspace = base / "workspace"
            workspace.mkdir()
            release = base / "release"
            output = release / "dataset"
            output.mkdir(parents=True)
            snapshot = release / "source_snapshot"
            snapshot.mkdir()
            (workspace / "algorithm.py").write_bytes(b"new implementation")
            (snapshot / "algorithm.py").write_bytes(b"old execution bytes")
            report = {"source_sha256": {"algorithm.py": hashlib.sha256(b"old execution bytes").hexdigest()}}
            with patch("scripts.audits.audit_full_line_artifacts.ROOT", workspace):
                # Windows CI can expose TEMP via its 8.3 alias; the audit
                # deliberately returns a resolved, canonical directory.
                self.assertEqual(execution_source_root(report, output), snapshot.resolve())
                with self.assertRaisesRegex(ValueError, "No complete hash-verified"):
                    execution_source_root(report, output, source_root=workspace)
                (snapshot / "algorithm.py").write_bytes(b"tampered archive")
                with self.assertRaisesRegex(ValueError, "No complete hash-verified"):
                    execution_source_root(report, output)

    def test_nonempty_output_is_never_overwritten(self):
        with TemporaryDirectory() as directory:
            evidence = Path(directory) / "report.json"
            evidence.write_text("preserve evidence", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                run_dataset("fixture", [frame()], directory)
            self.assertEqual(evidence.read_text(encoding="utf-8"), "preserve evidence")

    def test_truth_never_enters_algorithm_and_baseline_world_gets_xyz(self):
        sample = frame(world=True, truth=True)
        for method in METHODS:
            pipeline = FakePipeline(method)
            algorithm_call(pipeline, method, sample)
            kwargs = pipeline.calls[-1][2]
            self.assertNotIn("metadata", kwargs)
            self.assertNotIn("truth", kwargs)
            self.assertNotIn("physical_width_m", kwargs)
            self.assertEqual(kwargs["segments_world"].shape[-1], 3 if method == "protection_v1" else 2)
            self.assertEqual("parent_segments_world" in kwargs, method != "protection_v1")
            self.assertIn("motion_h", kwargs)

    def test_real_video_uses_independent_motion_not_annotation_motion(self):
        sample = frame(1, world=True, kind="real_contiguous_broadcast_frames")
        for method in METHODS:
            pipeline = FakePipeline(method)
            algorithm_call(pipeline, method, sample)
            self.assertNotIn("motion_h", pipeline.calls[-1][2])

    def test_exact_projected_width_invariant_applies_only_new_methods(self):
        pipeline = FakePipeline("full_parent", wrong_width=True)
        with self.assertRaisesRegex(ValueError, "projected endpoint widths"):
            compose_result(pipeline.result(), (60, 100), "full_parent")
        _, records = compose_result(pipeline.result(), (60, 100), "protection_v1")
        self.assertEqual(records[0]["projected_width_max_abs_difference_px"], 1.)

    def test_geometry_rotation_removed_by_camera_alignment(self):
        before = LineGeometry([10, 20], [50, 20], 3., 3.)
        transform = np.array([[0., -1., 80.], [1., 0., 0.], [0., 0., 1.]])
        after = before.transformed(transform)
        metrics = geometry_changes(before.to_dict(), after.to_dict(), transform)
        self.assertAlmostEqual(metrics["angle_change_degrees"], 0.)
        self.assertAlmostEqual(metrics["normal_endpoint_mae_px"], 0.)

    def test_warmup_separate_shared_profile_and_sparse_checkpoint_audit(self):
        made = []
        def factory(method, **kwargs):
            pipeline = FakePipeline(method, kwargs.get("width_profile"))
            made.append((method, kwargs, pipeline))
            return pipeline
        samples = [frame(0, "warmup", world=True, truth=True),
                   *[frame(i, world=True, truth=True) for i in range(1, 5)]]
        with TemporaryDirectory() as directory:
            output = Path(directory)
            report = run_dataset("fixture", samples, output, pipeline_factory=factory, make_video=False, save_every=99)
            self.assertEqual(report["summary"]["failed_frames"], 0)
            self.assertEqual(report["summary"]["warmup_frames"], 1)
            self.assertEqual(report["summary"]["live_frames"], 4)
            self.assertFalse(report["frames"][0]["artifacts"])
            self.assertEqual(report["summary"]["cached_frames"], 2)
            self.assertEqual(report["summary"]["methods"]["child_only"]["warmup_shared_profile_frames"], 1)
            child = next(entry for entry in made if entry[0] == "child_only")
            full = next(entry for entry in made if entry[0] == "full_parent")
            self.assertIs(child[1]["width_profile"], full[2].profile)
            orders = [row["method_execution_order"] for row in report["frames"][1:]]
            self.assertEqual(len({tuple(order) for order in orders}), 3)
            from scripts.audits.audit_full_line_artifacts import audit
            audited = audit(output)
            self.assertEqual(audited["cached_pixel_frames_verified"], 2)
            self.assertEqual(audited["uncached_live_pixel_frames_not_recomputed"], 2)
            self.assertEqual(audited["fixed_projected_width_invariants_verified"], 8)
            first = report["frames"][1]
            data_path = output / first["artifacts"]["arrays"]
            data_path.write_bytes(data_path.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "NPZ hash"):
                audit(output)

    def test_photo_no_accuracy_and_failure_is_not_zero_instability(self):
        def factory(method, **kwargs):
            return FakePipeline(method, wrong_width=method == "full_parent")
        with TemporaryDirectory() as directory:
            report = run_dataset("bad_width", [frame()], directory, pipeline_factory=factory, make_video=False)
            self.assertEqual(report["summary"]["failed_frames"], 1)
            self.assertEqual(report["summary"]["methods"]["full_parent"]["alpha_change"]["count"], 0)
        def okay(method, **kwargs):
            return FakePipeline(method)
        with TemporaryDirectory() as directory:
            report = run_dataset("photo", [frame(kind="original_roi")], directory, pipeline_factory=okay, make_video=False)
            for method in METHODS:
                self.assertIsNone(report["summary"]["methods"][method]["ground_truth"])
            self.assertEqual(report["width_profiles"]["fixture"]["mode"], "pixel_priors_no_physical_calibration")


if __name__ == "__main__":
    unittest.main()
