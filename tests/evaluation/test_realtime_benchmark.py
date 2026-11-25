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
from unittest.mock import patch

import numpy as np

from scripts.benchmarks.benchmark_realtime import (METHODS, ComparedSession, compare_array,
    compare_results, execution_sources, extract_snapshot_archive, file_hash, load_snapshot_package,
    native_backend_record, observation_workload, run_dataset, safe_snapshot_path,
    selected_methods, snapshot_evaluation_factory, verify_native_backend,
    verify_shared_scene_sources, verify_snapshot)
from tests.evaluation.test_full_line_runner import FakePipeline, frame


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
    def test_current_options_never_change_baseline_or_frozen_width_reference(self):
        options = dict(observer_workers=3, observer_execution="process", observer_options={"backend": "native"})
        session, created, _ = fake_session(current_kwargs=options)
        options["observer_options"]["backend"] = "python"
        session.prepare(frame(0, "warmup", world=True))
        session.prepare(frame(1, world=True))
        for method, kwargs, _ in created:
            if method.startswith("baseline_"):
                self.assertNotIn("observer_workers", kwargs)
                self.assertNotIn("observer_execution", kwargs)
                self.assertNotIn("observer_options", kwargs)
            else:
                self.assertEqual(kwargs["observer_workers"], 3)
                self.assertEqual(kwargs["observer_execution"], "process")
                if method == "current_lsd":
                    self.assertEqual(kwargs["observer_options"], {"backend": "native"})
                else:
                    self.assertNotIn("observer_options", kwargs)
        for invalid in ({"width_profile": {}}, {"estimate_motion": True},
                        {"observer_options": {"sample_spacing_px": 20.}}):
            with self.assertRaises(ValueError):
                fake_session(current_kwargs=invalid)
        session.close()

    def test_explicit_prestart_is_current_only_separate_and_opt_in(self):
        class Startable(ProfileFake):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.start_count = 0

            def start_observers(self):
                if self.method.startswith("baseline_"):
                    raise AssertionError("Baseline must never be prestarted")
                self.start_count += 1
                self.started_without_images = not self.calls
                return {"worker_pids": [101, 102, 103], "backend": "fixture"}

        session, created, _ = fake_session(candidate_type=Startable, observers=("lsd",),
            current_kwargs={"observer_workers": 3, "observer_execution": "process"}, start_observers=True)
        with TemporaryDirectory() as directory:
            report = run_dataset("prestarted", [frame()], directory, session)
        profile = report["profiles"]["fixture"]
        self.assertEqual(profile["observer_startup_mode"], "explicit_prestart")
        self.assertEqual(tuple(profile["observer_startup"]), ("current_lsd",))
        self.assertGreaterEqual(profile["observer_startup"]["current_lsd"]["wall_ms"], 0.)
        self.assertEqual(profile["observer_startup"]["current_lsd"]["info"]["worker_pids"], [101, 102, 103])
        for method, _, pipeline in created:
            self.assertEqual(pipeline.start_count, int(method == "current_lsd"))
            if method == "current_lsd":
                self.assertTrue(pipeline.started_without_images)

        lazy, created, _ = fake_session(candidate_type=Startable, observers=("lsd",))
        with TemporaryDirectory() as directory:
            report = run_dataset("lazy", [frame()], directory, lazy)
        self.assertTrue(all(pipeline.start_count == 0 for _, _, pipeline in created))
        self.assertEqual(report["profiles"]["fixture"]["observer_startup_mode"], "lazy_first_process_call")
        self.assertEqual(report["profiles"]["fixture"]["observer_startup"], {})

    def test_process_observer_copy_ipc_and_worker_records_are_preserved(self):
        class ProcessFixture(ProfileFake):
            def result(self):
                result = super().result()
                if self.method == "current_lsd":
                    result.diagnostics["process_observers"] = dict(status="observed",
                        startup_this_call_ms=0., copy_ms=.2, ipc_wall_ms=.6,
                        validation_ms=.1, total_ms=.9, submitted_jobs=3, joined_jobs=3,
                        shared_buffer_bytes=10000, input_copy_bytes=9000,
                        workers=[dict(pid=101, wall_ms=.4)])
                return result

        session, _, _ = fake_session(candidate_type=ProcessFixture, observers=("lsd",))
        with TemporaryDirectory() as directory:
            report = run_dataset("process_fixture", [frame(0), frame(1)], directory, session)
            rows = [json.loads(line) for line in (Path(directory) / "frames.jsonl").read_text().splitlines()]
        self.assertIsNone(rows[0]["methods"]["baseline_lsd"]["process_observers"])
        self.assertEqual(rows[0]["methods"]["current_lsd"]["process_observers"]["workers"],
                         [dict(pid=101, wall_ms=.4)])
        timing = report["summary"]["timing"]["current_lsd"]["all_live"]
        self.assertEqual(timing["process_observer_stages_ms"]["ipc_wall_ms"]["mean"], .6)
        self.assertEqual(timing["process_observer_workload"]["input_copy_bytes"]["count"], 2)
        self.assertEqual(timing["process_observer_workload"]["joined_jobs"]["mean"], 3)
        self.assertEqual(report["summary"]["numerical"]["lsd"]["bitwise_exact_frames"], 2)

    def test_owned_pipelines_close_on_scene_change_success_and_failure(self):
        class Closing(ProfileFake):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.close_count = 0

            def close(self):
                self.close_count += 1

        session, created, _ = fake_session(candidate_type=Closing, observers=("lsd",))
        session.prepare(frame(0))
        first = [pipeline for _, _, pipeline in created]
        later = frame(1)
        later.scene_id = later.metadata["width_session_id"] = "next"
        session.prepare(later)
        self.assertTrue(all(p.close_count == 1 for p in first))
        self.assertTrue(all(p.close_count == 0 for _, _, p in created[2:]))
        with TemporaryDirectory() as directory:
            run_dataset("close_success", [later], directory, session)
        session.close()  # Idempotent, no stale native workers remain owned.
        self.assertTrue(all(p.close_count == 1 for _, _, p in created))

        class Broken(Closing):
            def process_projected(self, *args, **kwargs):
                if self.method == "current_lsd":
                    raise RuntimeError("controlled inference failure")
                return super().process_projected(*args, **kwargs)

        session, created, _ = fake_session(candidate_type=Broken, observers=("lsd",))
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "controlled inference"):
                run_dataset("close_failure", [frame()], directory, session)
        self.assertTrue(all(p.close_count == 1 for _, _, p in created))

        class ConstructorFailure(Closing):
            def __init__(self, method, *args, **kwargs):
                if method == "current_lsd":
                    raise RuntimeError("controlled constructor failure")
                super().__init__(method, *args, **kwargs)

        session, created, _ = fake_session(candidate_type=ConstructorFailure, observers=("lsd",))
        with self.assertRaisesRegex(RuntimeError, "controlled constructor"):
            session.prepare(frame())
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0][2].close_count, 1)

    def test_native_fingerprints_detect_cached_loader_file_mutations(self):
        with TemporaryDirectory() as directory:
            paths = {name: Path(directory) / filename for name, filename in
                     (("source", "kernel.c"), ("manifest", "manifest.json"), ("binary", "library.bin"))}
            for path in paths.values():
                path.write_bytes(b"original")
            status = dict(available=True, reason="fixture_loaded")
            for name, path in paths.items():
                status[name + "_path"] = str(path)
                status[name + "_sha256"] = file_hash(path)
            record = native_backend_record("native", provider=lambda: status)
            self.assertEqual(record["resolved"], "native")
            verify_native_backend(record)
            paths["binary"].write_bytes(b"changed after loading")
            with self.assertRaisesRegex(ValueError, "changed during benchmark"):
                verify_native_backend(record)
            with self.assertRaisesRegex(ValueError, "loaded fingerprint"):
                native_backend_record("native", provider=lambda: status)
            disabled = native_backend_record("python", provider=lambda: self.fail("must not load"))
            self.assertEqual(disabled["files"], {})
            self.assertEqual(disabled["resolved"], "python")
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                native_backend_record("native", provider=lambda: dict(available=False, reason="not_built"))

    def test_execution_sources_include_native_code(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = ("pyproject.toml", "requirements.txt", "requirements-baseline.txt",
                       "core/pyproject.toml", "extras/pyproject.toml", "white_line/kernel.c",
                       "core/white_line/live.py", "core/white_line/kernel.h", "extras/white_line/pool.py",
                       "extras/white_line/lsd.cu", "extras/white_line/fit.cuh")
            generated = ("core/build/lib/white_line/live.py", "extras/build/lib/white_line/lsd.cu")
            for name in (*sources, *generated):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            with patch("scripts.benchmarks.benchmark_realtime.ROOT", root):
                records = execution_sources()
            self.assertEqual(set(records), set(sources))

    def test_temporal_geometry_and_max_errors_show_small_nonexact_changes(self):
        class Moving(ProfileFake):
            def result(self):
                result = super().result()
                if self.method == "current_lsd":
                    geometry = result.regions[0].geometry.translated(0., .125 * len(self.calls))
                    result.regions[0].geometry = result.regions[0].protection_geometry = geometry
                return result

        session, _, _ = fake_session(candidate_type=Moving, observers=("lsd",))
        with TemporaryDirectory() as directory:
            report = run_dataset("small_difference", [frame(0), frame(1)], directory, session)
        numerical = report["summary"]["numerical"]["lsd"]
        self.assertEqual(numerical["numeric_exact_frames"], 0)
        self.assertEqual(numerical["geometry_max_abs_difference"], .25)
        self.assertEqual(numerical["alpha_max_abs_difference"], 0.)
        temporal = report["summary"]["temporal_geometry"]
        self.assertEqual(temporal["baseline_lsd"]["normal_endpoint_mae_px"]["mean"], 0.)
        self.assertEqual(temporal["current_lsd"]["normal_endpoint_mae_px"]["mean"], .125)
        self.assertEqual(temporal["current_lsd"]["available_region_transitions"], 1)
        self.assertEqual(temporal["current_lsd"]["unavailable_region_transitions"], 5)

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

    def test_shared_scene_relocation_accepts_only_declared_import_and_path_changes(self):
        legacy = {
            "full_line_scenes.py": (
                "from pathlib import Path\n"
                "from .calibrated_data import transform\n"
                "from .evaluate_synthetic import texture\n"
                "from .integration import endpoints\n"
                "from .observations import geometry\n"
                "from .protection_scenes import alpha\n"
                "ROOT = Path(__file__).resolve().parents[1]\n"
                'SOURCE = {"source_file": "white_line/full_line_scenes.py"}\n'
                "def pixels(values):\n    return values * 2 + 1\n"),
            "protection_scenes.py": (
                "from .evaluate_synthetic import texture\n"
                "from .observations import geometry\n"
                'SOURCE = {"source_file": "white_line/protection_scenes.py"}\n'
                "def paint_alpha(values):\n    return values * 0.5\n"),
        }
        relocated = {
            "full_line_scenes.py": (
                "from pathlib import Path\n"
                "from experiments.data.calibrated_data import transform\n"
                "from experiments.evaluation.evaluate_synthetic import texture\n"
                "from white_line.integration import endpoints\n"
                "from white_line.observations import geometry\n"
                "from experiments.scenes.protection_scenes import alpha\n"
                "ROOT = Path(__file__).resolve().parents[2]\n"
                'SOURCE = {"source_file": "experiments/scenes/full_line_scenes.py"}\n'
                "def pixels(values):\n    return values * 2 + 1\n"),
            "protection_scenes.py": (
                "from experiments.evaluation.evaluate_synthetic import texture\n"
                "from white_line.observations import geometry\n"
                'SOURCE = {"source_file": "experiments/scenes/protection_scenes.py"}\n'
                "def paint_alpha(values):\n    return values * 0.5\n"),
        }
        with TemporaryDirectory() as directory:
            snapshot, current = Path(directory) / "snapshot", Path(directory) / "current"
            manifest = {"files": {}}
            for filename in legacy:
                original = snapshot / "white_line" / filename
                moved = current / "experiments/scenes" / filename
                original.parent.mkdir(parents=True, exist_ok=True)
                moved.parent.mkdir(parents=True, exist_ok=True)
                original.write_bytes(legacy[filename].encode())
                moved.write_bytes(relocated[filename].encode())
                manifest["files"]["white_line/" + filename] = {"sha256": file_hash(original)}
            records = verify_shared_scene_sources(snapshot, manifest, current_root=current)
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertEqual(record["comparison"], "whitelisted_source_layout_relocation")
                self.assertTrue(record["allowed_transformations_applied"])
                self.assertEqual(record["baseline_sha256"], file_hash(snapshot / record["baseline_path"]))
                self.assertEqual(record["current_sha256"], file_hash(current / record["current_path"]))
                self.assertNotEqual(record["baseline_sha256"], record["current_sha256"])
            # Changing pixel logic, another import, or whitespace must not be
            # hidden by the directory-migration compatibility allowance.
            changes = (("full_line_scenes.py", "values * 2 + 1", "values * 2 + 2"),
                       ("protection_scenes.py", "values * 0.5", "values * 0.75"),
                       ("full_line_scenes.py", "import transform", "import other_transform"),
                       ("full_line_scenes.py", "return values", "return  values"))
            for filename, before, after in changes:
                with self.subTest(filename=filename, changed=after):
                    moved = current / "experiments/scenes" / filename
                    moved.write_bytes(relocated[filename].replace(before, after).encode())
                    with self.assertRaisesRegex(ValueError, "beyond declared source relocation"):
                        verify_shared_scene_sources(snapshot, manifest, current_root=current)
                    moved.write_bytes(relocated[filename].encode())
            for filename, text in legacy.items():
                self.assertEqual((snapshot / "white_line" / filename).read_bytes(), text.encode())

    def test_snapshot_factory_uses_each_layouts_real_function_and_isolated_class(self):
        for layout in ("relocated", "historical", "core"):
            alias = "_realtime_factory_fixture_" + layout
            with self.subTest(layout=layout), TemporaryDirectory() as directory:
                snapshot = Path(directory)
                package_path = snapshot / ("core/white_line" if layout == "core" else "white_line")
                package_path.mkdir(parents=True)
                (package_path / "__init__.py").write_text("# isolated fixture\n", encoding="utf-8")
                (package_path / "full_line.py").write_text(
                    "class FullLineSegmenter:\n"
                    "    marker = 'snapshot-class-only'\n"
                    "    def __init__(self, **kwargs):\n"
                    "        self.arguments = kwargs\n", encoding="utf-8")
                factory_path = (snapshot / "experiments/evaluation/evaluate_refined.py"
                                if layout != "historical" else package_path / "evaluate_refined.py")
                factory_path.parent.mkdir(parents=True, exist_ok=True)
                factory_import = "from .full_line import FullLineSegmenter" if layout == "historical" else "from white_line.full_line import FullLineSegmenter"
                factory_path.write_text(
                    "def factory(method, *, session_id, units='metres', width_profile=None):\n"
                    "    " + factory_import + "\n"
                    "    return FullLineSegmenter(actual_factory_token='" + layout + "-constant-37',\n"
                    "        method=method, identity=session_id, units=units, width_profile=width_profile)\n",
                    encoding="utf-8")
                profile = {"frozen_fixture": 0.123}
                try:
                    package = load_snapshot_package(snapshot, alias=alias)
                    # A fallback to current runtime classes or the current
                    # evaluation factory must fail rather than pass silently.
                    with patch("white_line.full_line.FullLineSegmenter", side_effect=AssertionError("current class")), \
                            patch("experiments.evaluation.evaluate_refined.factory", side_effect=AssertionError("current factory")):
                        factory = snapshot_evaluation_factory(package)
                        result = factory("custom-fixture-method", session_id="fixture-session",
                                         units="fixture-units", width_profile=profile)
                    cls = importlib.import_module(alias + ".full_line").FullLineSegmenter
                    self.assertIs(type(result), cls)
                    self.assertEqual(result.marker, "snapshot-class-only")
                    self.assertEqual(type(result).__module__, alias + ".full_line")
                    self.assertEqual(result.arguments, dict(actual_factory_token=layout + "-constant-37",
                        method="custom-fixture-method", identity="fixture-session",
                        units="fixture-units", width_profile=profile))
                    self.assertEqual(Path(sys.modules[alias + ".full_line"].__file__).resolve(),
                                     (package_path / "full_line.py").resolve())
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
            for relative in ("white_line/unrecorded.py", "core/white_line/unrecorded.py",
                             "extras/white_line/unrecorded.py"):
                with self.subTest(unrecorded_path=relative):
                    extra = base / "source" / relative
                    extra.parent.mkdir(parents=True, exist_ok=True)
                    extra.write_text("# extra\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "Unrecorded"):
                        verify_snapshot(base / "source", manifest)
                    extra.unlink()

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
