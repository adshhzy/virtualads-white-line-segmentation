"""Small contract tests; no full-size benchmark or GPU task is run here."""
from copy import deepcopy
import importlib
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.benchmark_realtime import (METHODS, ComparedSession, compare_array,
    compare_results, extract_snapshot_archive, file_hash, load_snapshot_package,
    observation_workload, run_dataset, safe_snapshot_path, selected_methods, verify_snapshot)
from tests.test_full_line_runner import FakePipeline, frame


class ProfileFake(FakePipeline):
    @property
    def width_profile(self):
        return self.profile


def fake_session(*, candidate_type=ProfileFake, **session_options):
    created, references = [], []

    def factory(method, **kwargs):
        pipeline = candidate_type(method, kwargs.get("width_profile"))
        created.append((method, kwargs, pipeline))
        return pipeline

    def reference_factory(**kwargs):
        result = ProfileFake("reference")
        references.append(result)
        return result

    session = ComparedSession("unused_test_alias", factory=factory, reference_factory=reference_factory,
                              **session_options)
    return session, created, references


class RealtimeBenchmarkTests(unittest.TestCase):
    def test_selected_observer_rotates_only_its_pair_and_previews_one_row(self):
        session, created, _ = fake_session(observers=("lsd",))
        methods = ("baseline_lsd", "current_lsd")
        with TemporaryDirectory() as directory:
            report = run_dataset("seven_static", [frame(1), frame(2)], directory, session, preview_seven=True)
            self.assertEqual(report["methods"], methods)
            self.assertEqual(tuple(report["summary"]["numerical"]), ("lsd",))
            self.assertEqual(tuple(report["summary"]["timing"]), methods)
            self.assertEqual({method for method, _, _ in created}, set(methods))
            rows = [json.loads(line) for line in (Path(directory) / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["execution_order"], list(methods))
            self.assertEqual(rows[1]["execution_order"], list(reversed(methods)))
            self.assertEqual(tuple(rows[1]["preview"]["comparisons"]), ("lsd",))
            self.assertIn("Rows: lsd.", (Path(directory) / "index.html").read_text())
        for invalid in ((), ("lsd", "lsd"), ("hybrid",)):
            with self.assertRaises(ValueError):
                selected_methods(invalid)

    def test_external_motion_real_calls_pass_annotation_transform_without_metadata(self):
        session, created, _ = fake_session(observers=("lsd",), external_motion=True)
        first = frame(0, world=True, kind="real_contiguous_broadcast_frames", truth=True)
        later = frame(1, world=True, kind="real_contiguous_broadcast_frames", truth=True)
        session.prepare(first)
        for sample in (first, later):
            for method in session.methods:
                session.process(method, sample)
        for _, options, pipeline in created:
            self.assertFalse(options["estimate_motion"])
            self.assertIsNone(pipeline.calls[0][2]["motion_h"])
            np.testing.assert_array_equal(pipeline.calls[1][2]["motion_h"], later.motion_h)
            self.assertNotIn("metadata", pipeline.calls[1][2])
            self.assertNotIn("truth", pipeline.calls[1][2])
        # The default is intentionally the old independent image-motion path.
        historical, default_created, _ = fake_session(observers=("lsd",))
        historical.prepare(later)
        historical.process("current_lsd", later)
        current = next(p for method, _, p in default_created if method == "current_lsd")
        self.assertNotIn("motion_h", current.calls[0][2])
        self.assertTrue(all(options["estimate_motion"] for _, options, _ in default_created))

    def test_workload_counts_calls_not_segments_and_does_not_fabricate_old_pixel_count(self):
        result = ProfileFake("fixture").result()
        observation = dict(method="block_lsd_weighted_svd", tiles=[
            dict(reason="no_lsd_segments", lsd_segments=0),
            dict(reason="insufficient_local_contrast", lsd_segments=0),
            dict(reason="ok", lsd_segments=7)], lsd_segments=7,
            retained_edges=4, candidate_samples=8, deduplicated_samples=6,
            timings_ms=dict(lsd=2., sampling=1., total=5.))
        result.diagnostics = dict(parents={"center_midline": dict(observation=observation),
                                          "left_penalty_front": dict(observation=None)})
        old = observation_workload(result)
        self.assertEqual(old["totals"]["tiles"], 3)
        self.assertEqual(old["totals"]["lsd_calls"], 2)
        self.assertEqual(old["totals"]["lsd_segments"], 7)
        self.assertIsNone(old["totals"]["sampled_pixels"])
        self.assertEqual(old["stages_ms"]["total"], 5.)
        for index, tile in enumerate(observation["tiles"]):
            tile.update(tile_shape=[51, 161 - index], lsd_called=index != 1)
        current = observation_workload(result)
        self.assertEqual(current["totals"]["sampled_pixels"], 51 * (161 + 160 + 159))
        self.assertEqual(current["totals"]["lsd_calls"], 2)
        self.assertEqual(current["parents"]["center_midline"]["lsd_call_source"], "explicit")

    def test_streamed_snapshot_hashes_original_bytes_and_rejects_traversal_links(self):
        def archive(name, content=b"# immutable\n", *, symlink=False):
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as tar:
                member = tarfile.TarInfo(name)
                if symlink:
                    member.type, member.linkname = tarfile.SYMTYPE, "elsewhere.py"
                    tar.addfile(member)
                else:
                    member.size = len(content)
                    tar.addfile(member, io.BytesIO(content))
            stream.seek(0)
            return stream

        with TemporaryDirectory() as directory:
            root = Path(directory) / "snapshot"
            original = archive("white_line/__init__.py")
            import hashlib
            expected_archive_hash = hashlib.sha256(original.getvalue()).hexdigest()
            files, archive_hash = extract_snapshot_archive(original, root, ["white_line/__init__.py"])
            self.assertEqual(archive_hash, expected_archive_hash)
            self.assertEqual(files["white_line/__init__.py"]["sha256"], file_hash(root / "white_line/__init__.py"))
            for name in ("../escape.py", "/absolute.py", "C:/escape.py", "white_line\\escape.py", "white_line/a.py:stream"):
                with self.assertRaisesRegex(ValueError, "Unsafe snapshot"):
                    safe_snapshot_path(root, name)
            with self.assertRaisesRegex(ValueError, "Unsafe snapshot"):
                extract_snapshot_archive(archive("../escape.py"), root, ["../escape.py"])
            with self.assertRaisesRegex(ValueError, "linked snapshot"):
                extract_snapshot_archive(archive("link.py", symlink=True), root, ["link.py"])
            self.assertFalse((Path(directory) / "escape.py").exists())

    def test_baseline_alias_resolves_relative_imports_without_replacing_current_package(self):
        import white_line
        original = white_line
        alias = "_realtime_test_baseline"
        with TemporaryDirectory() as directory:
            package = Path(directory) / "white_line"
            package.mkdir()
            (package / "__init__.py").write_text("from .value import VALUE\n", encoding="utf-8")
            (package / "value.py").write_text("VALUE = 'immutable baseline'\n", encoding="utf-8")
            try:
                loaded = load_snapshot_package(directory, alias=alias)
                self.assertEqual(loaded.VALUE, "immutable baseline")
                self.assertIs(importlib.import_module("white_line"), original)
                self.assertEqual(Path(sys.modules[alias + ".value"].__file__).resolve(),
                                 (package / "value.py").resolve())
                with TemporaryDirectory() as other:
                    with self.assertRaisesRegex(ValueError, "another source tree"):
                        load_snapshot_package(other, alias=alias)
            finally:
                for name in list(sys.modules):
                    if name == alias or name.startswith(alias + "."):
                        del sys.modules[name]

    def test_snapshot_rejects_changed_bytes_or_unrecorded_python(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source/white_line/__init__.py"
            source.parent.mkdir(parents=True)
            source.write_text("# original\n", encoding="utf-8")
            manifest = base / "manifest.json"
            manifest.write_text(json.dumps({"schema": "realtime-source-snapshot-v1",
                "files": {"white_line/__init__.py": {"sha256": file_hash(source)}}}), encoding="utf-8")
            verify_snapshot(base / "source", manifest)
            source.write_text("# changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                verify_snapshot(base / "source", manifest)
            source.write_text("# original\n", encoding="utf-8")
            (source.parent / "unrecorded.py").write_text("# extra\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unrecorded"):
                verify_snapshot(base / "source", manifest)

    def test_world_profile_is_frozen_once_and_independently_loaded_whole(self):
        session, created, references = fake_session()
        self.assertIn("shared_width_warmup_ms", session.prepare(frame(0, "warmup", world=True)))
        session.prepare(frame(1, world=True))
        self.assertEqual(len(references), 1)
        self.assertEqual(len(created), 4)
        self.assertEqual({m for m, _, _ in created}, set(METHODS))
        loaded = [kwargs["width_profile"] for _, kwargs, _ in created]
        self.assertTrue(all(p == session.profile for p in loaded))
        self.assertEqual(len({id(p) for p in loaded}), 4)
        loaded[0]["widths_world"]["center_midline"] = .15
        with self.assertRaisesRegex(ValueError, "Frozen width profile differs"):
            session.check_profiles()

    def test_world_warmup_excluded_rotation_and_fixed_width_exactness(self):
        session, created, _ = fake_session()
        with TemporaryDirectory() as directory:
            report = run_dataset("small", [frame(0, "warmup", world=True),
                frame(1, world=True), frame(2, world=True), frame(3, world=True)], directory, session,
                steady_skip=1)
            summary = report["summary"]
            self.assertEqual(summary["warmup_frames"], 1)
            self.assertEqual(summary["live_frames"], 3)
            for method in METHODS:
                self.assertEqual(summary["timing"][method]["all_live"]["wall_ms"]["count"], 3)
                self.assertEqual(summary["timing"][method]["steady_live"]["wall_ms"]["count"], 2)
            for observer in ("lsd", "profile"):
                self.assertEqual(summary["numerical"][observer]["numeric_exact_frames"], 3)
                self.assertEqual(summary["numerical"][observer]["bitwise_exact_frames"], 3)
            rows = [json.loads(line) for line in (Path(directory) / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["methods"], {})
            self.assertEqual(rows[1]["execution_order"], list(METHODS))
            self.assertEqual(rows[2]["execution_order"], list(METHODS[1:] + METHODS[:1]))
            self.assertEqual(report["frames_sha256"], file_hash(Path(directory) / "frames.jsonl"))
            self.assertTrue(all(len(pipeline.calls) == 3 for _, _, pipeline in created))

    def test_direct_prior_warmup_preserves_history_without_fabricated_world_profile(self):
        session, created, references = fake_session()
        with TemporaryDirectory() as directory:
            report = run_dataset("direct", [frame(0, "warmup", truth=True), frame(1, truth=True)], directory, session)
            self.assertEqual(references, [])
            self.assertIsNone(report["profiles"]["fixture"]["profile"])
            for method in METHODS:
                self.assertEqual(report["summary"]["timing"][method]["direct_warmup"]["wall_ms"]["count"], 1)
                self.assertEqual(report["summary"]["timing"][method]["all_live"]["wall_ms"]["count"], 1)
            for _, _, pipeline in created:
                self.assertEqual([call[0] for call in pipeline.calls], ["projected", "projected"])
                self.assertIn("parent_priors", pipeline.calls[0][2])
                self.assertNotIn("metadata", pipeline.calls[0][2])
                self.assertNotIn("truth", pipeline.calls[0][2])

    def test_changed_alpha_is_not_hidden_by_geometry_and_sparse_evidence_is_saved(self):
        class Changed(ProfileFake):
            def result(self):
                result = super().result()
                if self.method == "current_profile":
                    result.regions[0].protection_alpha[14, 5] = .5
                return result
        session, _, _ = fake_session(candidate_type=Changed)
        with TemporaryDirectory() as directory:
            report = run_dataset("changed", [frame(1), frame(2)], directory, session, save_mismatches=1)
            self.assertEqual(report["summary"]["numerical"]["lsd"]["numeric_exact_frames"], 2)
            profile = report["summary"]["numerical"]["profile"]
            self.assertEqual(profile["numeric_exact_frames"], 0)
            self.assertEqual(profile["alpha_max_abs_difference"], .5)
            self.assertEqual(report["saved_mismatch_frames"], 1)
            with np.load(Path(directory) / "mismatches/00000.npz", allow_pickle=False) as data:
                self.assertEqual(data["current_profile__0__alpha"][14, 5], .5)
                self.assertEqual(data["baseline_profile__0__alpha"][14, 5], 1.)
                self.assertEqual(data["current_profile__0__input"].shape, (30, 40, 3))

    def test_missing_reordered_roi_and_width_updates_fail_closed(self):
        before = ProfileFake("before").result()
        after = deepcopy(before)
        after.regions.reverse()
        with self.assertRaisesRegex(ValueError, "region IDs"):
            compare_results(before, after)
        after = deepcopy(before)
        after.regions[0].protection_alpha = None
        with self.assertRaisesRegex(ValueError, "missing protection"):
            compare_results(before, after)
        after = ProfileFake("after", wrong_width=True).result()
        with self.assertRaisesRegex(ValueError, "frozen projected widths"):
            compare_results(before, after)

    def test_input_mutation_aborts_and_preserves_failure_record(self):
        class Mutating(ProfileFake):
            def process_projected(self, image, *args, **kwargs):
                if self.method == "current_lsd":
                    image[0, 0, 0] = 255
                return super().process_projected(image, *args, **kwargs)
        session, _, _ = fake_session(candidate_type=Mutating)
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "modified shared input"):
                run_dataset("mutated", [frame()], directory, session)
            row = json.loads((Path(directory) / "frames.jsonl").read_text())
            self.assertIn("current_lsd", row["error"]["message"])
            self.assertFalse((Path(directory) / "report.json").exists())

    def test_byte_equality_is_stricter_than_numeric_and_nan_is_never_equal(self):
        value = compare_array(np.array([0.]), np.array([-0.]))
        self.assertTrue(value["numeric_exact"])
        self.assertFalse(value["bitwise_exact"])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            compare_array(np.array([np.nan]), np.array([np.nan]))

    def test_existing_evidence_is_never_overwritten(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text("original", encoding="utf-8")
            session, _, _ = fake_session()
            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                run_dataset("unchanged", [], directory, session)
            self.assertEqual(path.read_text(), "original")

    def test_static_preview_has_pixel_exact_composites_and_no_broadcast_dependency(self):
        session, _, _ = fake_session()
        with TemporaryDirectory() as directory:
            report = run_dataset("seven_static", [frame()], directory, session, preview_seven=True)
            self.assertEqual(report["preview_html"]["frames"], 1)
            row = json.loads((Path(directory) / "frames.jsonl").read_text())
            for value in row["preview"]["comparisons"].values():
                self.assertTrue(value["composite_exact"])
                self.assertEqual(value["alpha_max_abs_difference"], 0.)
            self.assertTrue((Path(directory) / row["preview"]["path"]).is_file())
            self.assertNotIn("ts_worldcup", (Path(directory) / "index.html").read_text())


if __name__ == "__main__":
    unittest.main()
