"""Compare immutable and current EMA implementations without changing old harnesses.

Only independent segmenter calls are timed. Input generation, shared frozen-v1
width calibration, validation, hashing and optional mismatch caches are outside
those intervals. This CPU benchmark does not include rendering or video I/O.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import html
import importlib
import importlib.util
import json
from pathlib import Path
from pathlib import PurePosixPath
import re
import subprocess
import sys
import tarfile
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.source_files import PACKAGE_DIRS, source_hashes

METHODS = ("baseline_lsd", "current_lsd", "baseline_profile", "current_profile")
PAIRS = (("baseline_lsd", "current_lsd"), ("baseline_profile", "current_profile"))
IDS = ("center_midline", "left_penalty_front", "right_penalty_front")
GEOMETRIES = ("geometry", "protection_geometry", "raw_protection_geometry")
ARRAYS = ("projected_endpoints", "geometry_band", "visible_mask", "visible_confidence",
          "search_band", "target_extent", "protection_alpha", "raw_protection_alpha")
INPUT_ARRAYS = ("image", "world_to_image", "parent_segments_world", "segments_world",
                "motion_h", "occlusion_mask")
# Independently measured GPU integration files; never imported by this CPU path.
EXCLUDED_GPU_SOURCES = ("white_line/render_inputs.py", "scripts/integration/check_realtime_renderer.py")


def selected_methods(observers):
    observers = tuple(observers)
    if not observers or len(set(observers)) != len(observers) or any(
            observer not in ("lsd", "profile") for observer in observers):
        raise ValueError("Choose unique lsd/profile observers")
    return tuple(method for observer in observers for method in ("baseline_" + observer, "current_" + observer))


def comparison_pairs(methods):
    return tuple(pair for pair in PAIRS if all(method in methods for method in pair))


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def canonical(value):
    return json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_snapshot_path(root, name):
    """Git/tar names are POSIX paths; Windows drives/ADS/backslashes are rejected."""
    relative = PurePosixPath(name)
    if (not name or relative.is_absolute() or ".." in relative.parts or "\\" in name
            or ":" in name or "\x00" in name):
        raise ValueError("Unsafe snapshot path: " + name)
    target = (Path(root) / Path(*relative.parts)).resolve()
    if target == Path(root).resolve() or not target.is_relative_to(Path(root).resolve()):
        raise ValueError("Unsafe snapshot path: " + name)
    return target


def extract_snapshot_archive(stream, snapshot, expected_paths, *, max_bytes=16 * 1024 * 1024):
    """Extract a bounded streamed Git tar, checking paths and every output hash."""
    class HashedReader:
        def __init__(self, source):
            self.source, self.hash = source, hashlib.sha256()

        def read(self, size=-1):
            data = self.source.read(size)
            self.hash.update(data)
            return data

    reader, files, total = HashedReader(stream), {}, 0
    expected_paths = set(expected_paths)
    with tarfile.open(fileobj=reader, mode="r|") as archive:
        for member in archive:
            path = safe_snapshot_path(snapshot, member.name)
            if member.isdir():
                continue
            if not member.isfile() or member.name not in expected_paths or member.name in files:
                raise ValueError("Unexpected or linked snapshot member: " + member.name)
            total += member.size
            if total > max_bytes:
                raise ValueError("Snapshot exceeds bounded source-only archive size")
            path.parent.mkdir(parents=True, exist_ok=True)
            source, digest = archive.extractfile(member), hashlib.sha256()
            with path.open("xb") as destination:
                while True:
                    chunk = source.read(65536)
                    if not chunk:
                        break
                    destination.write(chunk)
                    digest.update(chunk)
            if path.stat().st_size != member.size or file_hash(path) != digest.hexdigest():
                raise ValueError("Snapshot extraction integrity failure")
            files[member.name] = dict(sha256=digest.hexdigest(), bytes=member.size)
    # Include tar padding in the archive digest without buffering the archive.
    while reader.read(65536):
        pass
    if set(files) != expected_paths:
        raise ValueError("Git archive omitted a selected baseline file")
    return files, reader.hash.hexdigest()


def create_snapshot(snapshot, manifest_path, *, baseline_ref="b509909", repository=ROOT):
    snapshot, manifest_path = Path(snapshot).resolve(), Path(manifest_path).resolve()
    if snapshot.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite a baseline snapshot or its manifest")
    repository = Path(repository).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "--verify", baseline_ref + "^{commit}"],
                                    cwd=repository, text=True).strip()
    if len(commit) != 40 or not all(c in "0123456789abcdef" for c in commit):
        raise ValueError("Unexpected resolved Git commit")
    paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "-z", commit],
                                    cwd=repository).decode("utf-8").split("\0")
    paths = [p for p in paths if p and not p.startswith("outputs/")]
    for path in paths:
        safe_snapshot_path(snapshot, path)
    roots = sorted({path.split("/")[0] for path in paths})
    process = subprocess.Popen(["git", "archive", "--format=tar", commit, "--", *roots],
        cwd=repository, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        files, archive_hash = extract_snapshot_archive(process.stdout, snapshot, paths)
        error = process.stderr.read().decode("utf-8", errors="replace")
        if process.wait() != 0:
            raise RuntimeError("git archive failed: " + error)
    except BaseException:
        if process.poll() is None:
            process.terminate()
        process.communicate()
        raise
    finally:
        process.stdout.close()
        process.stderr.close()
    manifest = dict(schema="realtime-source-snapshot-v1", created_utc=datetime.now(timezone.utc).isoformat(),
        repository_commit=commit, requested_ref=baseline_ref, snapshot_path=str(snapshot),
        archive_sha256=archive_hash, files=files, file_count=len(files),
        total_bytes=sum(v["bytes"] for v in files.values()),
        scope="All tracked files except outputs/; streamed from immutable Git objects. Public image caches/dependency environments are external.")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    verify_snapshot(snapshot, manifest_path)
    return manifest


def array_record(value):
    if value is None:
        return None
    value = np.asarray(value)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite numeric output/input")
    return dict(shape=list(value.shape), dtype=value.dtype.str,
                sha256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())


def verify_snapshot(snapshot, manifest_path):
    """Fail closed before importing a snapshot; no trust in directory names."""
    snapshot, manifest_path = Path(snapshot).resolve(), Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "realtime-source-snapshot-v1" or not manifest.get("files"):
        raise ValueError("Unknown or empty baseline source manifest")
    for name, entry in manifest["files"].items():
        path = (snapshot / name).resolve()
        if not path.is_relative_to(snapshot) or not path.is_file() or file_hash(path) != entry["sha256"]:
            raise ValueError("Baseline snapshot SHA mismatch: " + name)
    # Unrecorded Python files could be imported and would invalidate the oracle.
    if any(p.relative_to(snapshot).as_posix() not in manifest["files"]
           for folder in (*PACKAGE_DIRS, "experiments", "examples")
           for p in (snapshot / folder).rglob("*.py")):
        raise ValueError("Unrecorded Python file in baseline package")
    return manifest


def load_snapshot_package(snapshot, *, alias="_realtime_immutable_baseline"):
    snapshot = Path(snapshot).resolve()
    # Full checkouts retain the archive/compat namespace, which also supplies
    # optional historical observers. A deployable-core-only snapshot can be
    # isolated through its own package entry without consulting current code.
    path = next((candidate for candidate in (snapshot / "white_line/__init__.py",
                                             snapshot / "core/white_line/__init__.py")
                 if candidate.is_file()), None)
    if alias == "white_line" or not alias.isidentifier():
        raise ValueError("Snapshot requires an independent package alias")
    if alias in sys.modules:
        module = sys.modules[alias]
        if path is None or Path(module.__file__).resolve() != path:
            raise ValueError("Snapshot package alias already belongs to another source tree")
        return module
    if path is None:
        raise ValueError("Snapshot has no white_line package entry")
    spec = importlib.util.spec_from_file_location(alias, path,
        submodule_search_locations=[str(path.parent)])
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import baseline package")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(alias, None)
        raise
    return module


def execution_sources():
    return source_hashes(ROOT, excluded=EXCLUDED_GPU_SOURCES)


def verify_shared_scene_sources(snapshot, manifest, *, current_root=ROOT):
    """Accept exact scene bytes, or only the declared source-layout relocation.

    No function bodies, whitespace or arbitrary imports are ignored. Historical
    snapshots retain their original names and hashes in the returned evidence.
    """
    relocations = (
        (b"from .calibrated_data import", b"from experiments.data.calibrated_data import"),
        (b"from .evaluate_synthetic import", b"from experiments.evaluation.evaluate_synthetic import"),
        (b"from .integration import", b"from white_line.integration import"),
        (b"from .observations import", b"from white_line.observations import"),
        (b"from .protection_scenes import", b"from experiments.scenes.protection_scenes import"),
        (b"ROOT = Path(__file__).resolve().parents[1]", b"ROOT = Path(__file__).resolve().parents[2]"),
        (b'"source_file": "white_line/full_line_scenes.py"', b'"source_file": "experiments/scenes/full_line_scenes.py"'),
        (b'"source_file": "white_line/protection_scenes.py"', b'"source_file": "experiments/scenes/protection_scenes.py"'),
    )
    snapshot, current_root = Path(snapshot), Path(current_root)
    records = []
    for filename in ("full_line_scenes.py", "protection_scenes.py"):
        paths = ("experiments/scenes/" + filename, "white_line/" + filename)
        old = next((name for name in paths if name in manifest["files"]), None)
        current = next((name for name in paths if (current_root / name).is_file()), None)
        if old is None or current is None:
            raise ValueError("Missing shared scene generator: " + filename)
        original = (snapshot / old).read_bytes()
        actual = (current_root / current).read_bytes()
        original_sha = hashlib.sha256(original).hexdigest()
        if original_sha != manifest["files"][old]["sha256"]:
            raise ValueError("Baseline scene generator changed: " + old)
        rewritten, applied = original, []
        if old.startswith("white_line/") and current.startswith("experiments/scenes/"):
            for before, after in relocations:
                if before.startswith((b"from ", b"ROOT =")):
                    pattern = rb"(?m)^([ \t]*)" + re.escape(before)
                    updated = re.sub(pattern, lambda match: match[1] + after, rewritten)
                else:
                    updated = rewritten.replace(before, after)
                if updated != rewritten:
                    rewritten = updated
                    applied.append(dict(before=before.decode(), after=after.decode()))
        if actual != rewritten:
            raise ValueError("Scene generator changed beyond declared source relocation: " + filename)
        records.append(dict(baseline_path=old, current_path=current,
            baseline_sha256=original_sha, current_sha256=hashlib.sha256(actual).hexdigest(),
            comparison="whitelisted_source_layout_relocation" if applied else "byte_identical",
            allowed_transformations_applied=applied))
    return records


def snapshot_evaluation_factory(package):
    """Load the snapshot's actual factory, rebinding only its runtime imports.

    Importing a new experiments factory normally would bind its absolute
    white_line imports to the current implementation, invalidating the oracle.
    Its verified function body instead runs in a separate, otherwise empty
    scope. Missing future globals fail explicitly rather than using current code.
    """
    source_root = Path(package.__file__).resolve().parent.parent
    if (source_root.name == "core"
            and not (source_root / "white_line/evaluate_refined.py").is_file()
            and not (source_root / "experiments/evaluation/evaluate_refined.py").is_file()):
        source_root = source_root.parent
    if (source_root / "white_line/evaluate_refined.py").is_file():
        return importlib.import_module(package.__name__ + ".evaluate_refined").factory
    relocated = source_root / "experiments/evaluation/evaluate_refined.py"
    if not relocated.is_file():
        raise ValueError("Snapshot has neither historical nor relocated evaluation factory")
    alias = package.__name__
    parsed = ast.parse(relocated.read_text(encoding="utf-8"), filename=str(relocated))
    functions = [node for node in parsed.body
                 if isinstance(node, ast.FunctionDef) and node.name == "factory"]
    if len(functions) != 1:
        raise ValueError("Snapshot evaluation source must define exactly one factory")

    class BindSnapshotImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.level:
                raise ValueError("Relocated snapshot factory has unsupported relative imports")
            if node.module == "white_line" or (node.module or "").startswith("white_line."):
                node.module = alias + node.module[len("white_line"):]
            elif node.module == "experiments" or (node.module or "").startswith("experiments."):
                raise ValueError("Snapshot factory cannot import current experiments")
            return node

        def visit_Import(self, node):
            if any(item.name.split(".")[0] in ("white_line", "experiments") for item in node.names):
                raise ValueError("Snapshot factory runtime imports must use from ... import")
            return node

    function = BindSnapshotImports().visit(functions[0])
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    scope = {"__name__": alias + ".isolated_evaluation_factory"}
    exec(compile(module, str(relocated), "exec"), scope)
    return scope["factory"]


def native_backend_record(requested=None, *, provider=None):
    """Resolve before timing, independently verifying the optional C build bytes.

    The loader deliberately caches its decision. Re-hashing its referenced files
    here and after inference detects mutation even when that decision is cached.
    Python-only runs do not load or fingerprint an unused native binary.
    """
    requested = requested or "auto"
    if requested == "python":
        return dict(requested=requested, resolved="python", files={},
                    load_before_timing=False, status=dict(reason="explicit_python"))
    if requested not in ("auto", "native"):
        raise ValueError("Unknown native backend request")
    if provider is None:
        from white_line._native_lsd import backend_status
        provider = backend_status
    status = dict(provider())
    files = {}
    for kind in ("source", "manifest", "binary"):
        raw = status.get(kind + "_path")
        if raw is None:
            continue
        path = Path(raw).resolve()
        digest = file_hash(path) if path.is_file() else None
        expected = status.get(kind + "_sha256")
        if expected is not None and digest != expected:
            raise ValueError("Native backend file differs from loaded fingerprint: " + kind)
        files[kind] = dict(path=str(path), sha256=digest,
                           bytes=path.stat().st_size if path.is_file() else None)
    available = bool(status.get("available"))
    if available and any(not files.get(kind, {}).get("sha256") for kind in ("source", "manifest", "binary")):
        raise ValueError("Available native backend lacks a complete file fingerprint")
    if requested == "native" and not available:
        raise RuntimeError("Native backend requested but unavailable: " + str(status.get("reason")))
    return dict(requested=requested, resolved="native" if available else "python",
                load_before_timing=True, status=status, files=files)


def verify_native_backend(record):
    for kind, value in record["files"].items():
        path = Path(value["path"])
        actual = file_hash(path) if path.is_file() else None
        if actual != value["sha256"]:
            raise ValueError("Native backend changed during benchmark: " + kind)


def loaded_package_sources(alias, root):
    root = Path(root).resolve()
    result = {}
    for name, module in list(sys.modules.items()):
        if name != alias and not name.startswith(alias + "."):
            continue
        path = getattr(module, "__file__", None)
        if not path:
            continue
        path = Path(path).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Package imported outside expected source root: " + name)
        result[name] = dict(path=path.relative_to(root).as_posix(), sha256=file_hash(path))
    return result


class ComparedSession:
    """Independent before/after trackers, one unchanged historical width warmup."""
    def __init__(self, baseline_alias, *, factory=None, reference_factory=None, fallback_width=.12,
                 observers=("lsd", "profile"), external_motion=False, current_kwargs=None,
                 start_observers=False):
        self.methods = selected_methods(observers)
        self.external_motion = bool(external_motion)
        self.prestart_observers = bool(start_observers)
        self.current_kwargs = deepcopy(current_kwargs or {})
        if set(self.current_kwargs) - {"observer_workers", "observer_options", "observer_execution"}:
            raise ValueError("Current-only benchmark options must not override stream or width settings")
        if set(self.current_kwargs.get("observer_options", {})) - {"backend"}:
            raise ValueError("Current-only observer options may select a backend, not tune thresholds")
        if factory is None:
            old = importlib.import_module(baseline_alias + ".full_line").FullLineSegmenter
            current = importlib.import_module("white_line.full_line").FullLineSegmenter

            def factory(method, **kwargs):
                cls = old if method.startswith("baseline_") else current
                return cls(observer_mode=method.split("_", 1)[1], tracking_mode="ema", **kwargs)
        if reference_factory is None:
            reference_factory = importlib.import_module(
                baseline_alias + ".baselines.full_line_v1.full_line").FullLineSegmenter
        self.factory, self.reference_factory = factory, reference_factory
        self.fallback_width = fallback_width
        self.session = None
        self.profiles = {}
        self.pipelines = {}
        self.profile = None
        self.reference = None

    def close(self):
        """Release owned worker pools after success, failure, or scene changes."""
        owned = [*self.pipelines.values(), self.reference]
        self.pipelines, self.reference = {}, None
        self.session = None
        errors = []
        for pipeline in owned:
            close = getattr(pipeline, "close", None)
            if close is not None:
                try:
                    close()
                except BaseException as error:
                    errors.append(error)
        if errors:
            raise errors[0]

    def prepare(self, sample):
        from experiments.evaluation.evaluate_full_line import algorithm_call
        key = str(sample.metadata.get("width_session_id", sample.scene_id))
        direct = sample.world_to_image is None
        if key != self.session:
            self.close()
            self.session, self.direct = key, direct
            self.profile, self.pipelines = None, {}
            self.units = ("normalized_pitch_chart" if
                sample.metadata.get("kind") == "real_contiguous_broadcast_frames" else "metres")
            self.record = dict(mode="pixel_priors" if direct else "shared_frozen_full_line_v1_warmup",
                units="pixels" if direct else self.units, warmup_frames=0, profile=None,
                observer_startup_mode="explicit_prestart" if self.prestart_observers else "lazy_first_process_call",
                observer_startup={})
            self.profiles[key] = self.record
            if direct:
                self._instantiate()
            else:
                self.reference = self.reference_factory(match_id=key, coordinate_units=self.units,
                                                        estimate_motion=not self.external_motion)
        elif direct != self.direct:
            raise ValueError("Input mode changed within a width session")
        if sample.phase not in ("warmup", "live"):
            raise ValueError("Unknown phase")
        if sample.phase == "warmup":
            if self.profile is not None:
                raise ValueError("Warmup resumed after immutable profile was frozen")
            self.record["warmup_frames"] += 1
            if not direct:
                start = perf_counter()
                diagnostic = algorithm_call(self.reference, "full_line_v1", sample, warmup=True)
                return dict(shared_width_warmup_ms=(perf_counter() - start) * 1000.,
                            shared_width_diagnostic=diagnostic)
        elif not direct and self.profile is None:
            start = perf_counter()
            self.profile = deepcopy(self.reference.freeze_widths(fallback_widths=self.fallback_width))
            self.record.update(profile=deepcopy(self.profile), explicit_fallback=self.fallback_width,
                               freeze_ms=(perf_counter() - start) * 1000.)
            start = perf_counter()
            self._instantiate()
            elapsed = (perf_counter() - start) * 1000.
            self.record["load_profiles_ms"] = elapsed
            if len(self.methods) == 4:
                self.record["load_four_profiles_ms"] = elapsed
        return None

    def _instantiate(self):
        self.pipelines = {}
        try:
            for method in self.methods:
                options = dict(match_id=self.session, coordinate_units=self.units,
                               estimate_motion=not self.external_motion)
                if self.profile is not None:
                    options["width_profile"] = deepcopy(self.profile)
                if method.startswith("current_"):
                    current = deepcopy(self.current_kwargs)
                    if method != "current_lsd":
                        current.pop("observer_options", None)
                    options.update(current)
                self.pipelines[method] = self.factory(method, **options)
                if self.prestart_observers and method.startswith("current_"):
                    start_observers = getattr(self.pipelines[method], "start_observers", None)
                    if start_observers is None:
                        raise ValueError("Current pipeline does not support explicit observer startup")
                    start = perf_counter()
                    info = start_observers()
                    elapsed = (perf_counter() - start) * 1000.
                    self.record["observer_startup"][method] = dict(wall_ms=elapsed, info=jsonable(info))
            self.check_profiles()
        except BaseException:
            self.close()
            raise

    def check_profiles(self):
        if self.profile is not None:
            for method, pipeline in self.pipelines.items():
                if canonical(pipeline.width_profile) != canonical(self.profile):
                    raise ValueError("Frozen width profile differs: " + method)

    def process(self, method, sample):
        from experiments.evaluation.evaluate_full_line import algorithm_call
        if self.external_motion:
            # This performance-only option deliberately uses provided transforms
            # for real footage too. Do not change the historical evaluation
            # runner, where real image motion is estimated independently.
            pipeline = self.pipelines[method]
            common = dict(scene_id=sample.scene_id, occlusion_mask=sample.occlusion_mask,
                calibration_confidence=sample.metadata.get("calibration_confidence", 1.),
                force_cut=bool(sample.force_cut), motion_h=sample.motion_h)
            if sample.world_to_image is None:
                return pipeline.process_projected(sample.image, sample.frame_id, sample.timestamp_ms,
                    priors=sample.priors, parent_priors=sample.parent_priors, **common)
            return pipeline.process(sample.image, sample.frame_id, sample.timestamp_ms,
                world_to_image=sample.world_to_image, parent_segments_world=sample.parent_segments_world,
                segments_world=sample.segments_world, **common)
        return algorithm_call(self.pipelines[method], method, sample)


def input_record(sample):
    record = {name: array_record(getattr(sample, name, None)) for name in INPUT_ARRAYS}
    record.update(scene_id=sample.scene_id, frame_id=sample.frame_id, timestamp_ms=sample.timestamp_ms,
        phase=sample.phase, force_cut=bool(sample.force_cut), priors=jsonable(sample.priors),
        parent_priors=jsonable(sample.parent_priors),
        calibration_confidence=sample.metadata.get("calibration_confidence", 1.))
    record["sha256"] = hashlib.sha256(canonical(record).encode()).hexdigest()
    return record


def geometry_array(value):
    return None if value is None else np.r_[value.p0, value.p1, value.width0, value.width1]


def compare_array(before, after):
    if before is None or after is None:
        exact = before is None and after is None
        return dict(numeric_exact=exact, bitwise_exact=exact, max_abs_difference=0. if exact else None,
                    different_values=0 if exact else None)
    before, after = np.asarray(before), np.asarray(after)
    array_record(before), array_record(after)  # Reject NaN/Inf, including identical NaN payloads.
    if before.shape != after.shape or before.dtype != after.dtype:
        return dict(numeric_exact=False, bitwise_exact=False, max_abs_difference=None,
                    different_values=None, reason="shape_or_dtype_changed")
    equal = bool(np.array_equal(before, after))
    bitwise = before.tobytes() == after.tobytes()
    return dict(numeric_exact=equal, bitwise_exact=bitwise,
        max_abs_difference=float(np.max(np.abs(before.astype(np.float64) - after.astype(np.float64))))
            if before.size and not equal else 0.,
        different_values=int(np.count_nonzero(before != after)))


def compare_results(before, after):
    records = []
    before_ids, after_ids = tuple(r.region_id for r in before.regions), tuple(r.region_id for r in after.regions)
    if before_ids != IDS or after_ids != IDS:
        raise ValueError("Result is missing, duplicating or reordering fixed region IDs")
    for old, new in zip(before.regions, after.regions):
        same_bbox = jsonable(old.bbox) == jsonable(new.bbox)
        same_status = old.status == new.status
        arrays = {key: compare_array(getattr(old, key, None), getattr(new, key, None)) for key in ARRAYS}
        geometry = {key: compare_array(geometry_array(getattr(old, key, None)),
                    geometry_array(getattr(new, key, None))) for key in GEOMETRIES}
        for item in (old, new):
            if item.bbox is not None:
                if item.protection_alpha is None or item.protection_geometry is None:
                    raise ValueError("Available ROI has missing protection output")
                x0, y0, x1, y1 = item.bbox
                if np.asarray(item.protection_alpha).shape != (y1 - y0, x1 - x0):
                    raise ValueError("Local protection alpha does not match bbox")
                alpha = np.asarray(item.protection_alpha)
                if np.any((alpha < 0) | (alpha > 1)):
                    raise ValueError("Protection alpha is outside [0,1]")
                expected = geometry_array(item.raw_protection_geometry)[-2:]
                actual = geometry_array(item.protection_geometry)[-2:]
                if not np.array_equal(expected, actual):
                    raise ValueError("Live output changed frozen projected widths")
        checks = list(arrays.values()) + list(geometry.values())
        records.append(dict(region_id=old.region_id, bbox_equal=same_bbox, status_equal=same_status,
            arrays=arrays, geometry=geometry,
            numeric_exact=same_bbox and same_status and all(c["numeric_exact"] for c in checks),
            bitwise_exact=same_bbox and same_status and all(c["bitwise_exact"] for c in checks)))
    return dict(numeric_exact=all(r["numeric_exact"] for r in records),
                bitwise_exact=all(r["bitwise_exact"] for r in records), regions=records)


def output_record(result):
    return [dict(region_id=r.region_id, bbox=jsonable(r.bbox), status=r.status,
        geometry={key: jsonable(geometry_array(getattr(r, key, None))) for key in GEOMETRIES},
        arrays={key: array_record(getattr(r, key, None)) for key in ARRAYS}) for r in result.regions]


def observation_workload(result):
    """Read completed diagnostics outside timing; never reconstruct crop pixels.

    Old LSD releases expose the early-return reason but not a detector-call
    counter or tile shape. Call counts follow that documented control flow;
    pixel counts remain unavailable rather than pretending a nominal tile size
    is the actual work. Named observer timers are sums across parents, not an
    exhaustive partition or elapsed wall time when parent tasks run in parallel.
    Minimal diagnostics supply actual aggregate counters without a tile list;
    missing data remains unavailable rather than becoming a fabricated zero.
    """
    parents, stages = {}, {}
    for name, parent in result.diagnostics.get("parents", {}).items():
        observation = parent.get("observation")
        if observation is None:
            continue
        for key, value in observation.get("timings_ms", {}).items():
            stages[key] = stages.get(key, 0.) + float(value)
        tiles = observation.get("tiles")
        is_lsd = observation.get("method") == "block_lsd_weighted_svd"
        blocks = observation.get("block_count")
        if blocks is None and tiles is not None:
            blocks = len(tiles)
        calls, call_source = observation.get("lsd_calls"), None
        if calls is not None:
            call_source = "aggregate"
        elif is_lsd and tiles is not None:
            calls = sum(bool(tile.get("lsd_called", tile.get("reason") not in
                ("insufficient_observed_pixels", "insufficient_local_contrast"))) for tile in tiles)
            call_source = ("explicit" if all("lsd_called" in tile for tile in tiles)
                           else "early_return_reason")
        pixels = observation.get("pixel_count")
        if pixels is None and is_lsd and tiles is not None and all("tile_shape" in tile for tile in tiles):
            pixels = sum(int(np.prod(tile["tile_shape"])) for tile in tiles)
        parents[name] = dict(tiles=blocks, block_count=blocks, lsd_calls=calls,
            sampled_pixels=pixels, pixel_count=pixels, lsd_call_source=call_source,
            lsd_segments=observation.get("lsd_segments"),
            retained_edges=observation.get("retained_edges"),
            candidate_samples=observation.get("candidate_samples"),
            deduplicated_samples=observation.get("deduplicated_samples"),
            paired_samples=observation.get("paired_samples"),
            single_edge_samples=observation.get("single_edge_samples"),
            duplicate_samples_removed=observation.get("duplicate_samples_removed"),
            evidence_backend=observation.get("evidence_backend"),
            native_tiles=observation.get("native_tiles"),
            native_fallback_tiles=observation.get("native_fallback_tiles"))
    totals = {}
    for key in ("tiles", "block_count", "lsd_calls", "sampled_pixels", "pixel_count", "lsd_segments", "retained_edges",
                "candidate_samples", "deduplicated_samples", "paired_samples", "single_edge_samples",
                "duplicate_samples_removed", "native_tiles", "native_fallback_tiles"):
        values = [parent[key] for parent in parents.values()]
        totals[key] = sum(values) if values and all(value is not None for value in values) else None
    return dict(totals=totals, parents=parents, stages_ms=stages)


def statistics(values):
    values = np.asarray(values, np.float64)
    return dict(count=len(values), mean=float(values.mean()) if values.size else None,
        p50=float(np.percentile(values, 50)) if values.size else None,
        p95=float(np.percentile(values, 95)) if values.size else None,
        max=float(values.max()) if values.size else None)


def summarize(rows, *, steady_skip=3, methods=METHODS):
    result = dict(frames=len(rows), warmup_frames=sum(r["phase"] == "warmup" for r in rows),
        live_frames=sum(r["phase"] == "live" for r in rows),
        failed_frames=sum(bool(r.get("error")) for r in rows), timing={}, numerical={}, temporal_geometry={})
    for method in methods:
        groups = {}
        for group in ("all_live", "steady_live", "direct_warmup"):
            subset = [r for r in rows if method in r.get("methods", {}) and not r.get("error") and
                ((group == "direct_warmup" and r["phase"] == "warmup") or
                 (group != "direct_warmup" and r["phase"] == "live" and
                  (group != "steady_live" or r["frames_after_cut"] >= steady_skip)))]
            stages = sorted({key for r in subset for key in r["methods"][method]["pipeline_ms"]})
            groups[group] = {key: statistics([r["methods"][method][key] for r in subset])
                            for key in ("wall_ms", "process_cpu_ms")}
            groups[group]["stages_ms"] = {key: statistics([r["methods"][method]["pipeline_ms"][key]
                for r in subset if key in r["methods"][method]["pipeline_ms"]]) for key in stages}
            workload = [r["methods"][method]["observation_workload"] for r in subset
                        if "observation_workload" in r["methods"][method]]
            keys = sorted({key for value in workload for key in value["totals"]})
            groups[group]["observation_workload"] = {key: statistics([value["totals"][key]
                for value in workload if value["totals"].get(key) is not None]) for key in keys}
            keys = sorted({key for value in workload for key in value["stages_ms"]})
            groups[group]["observation_stages_ms"] = {key: statistics([value["stages_ms"][key]
                for value in workload if key in value["stages_ms"]]) for key in keys}
            process_observers = [r["methods"][method]["process_observers"] for r in subset
                                 if r["methods"][method].get("process_observers") is not None]
            groups[group]["process_observer_stages_ms"] = {
                key: statistics([value[key] for value in process_observers if value.get(key) is not None])
                for key in ("startup_this_call_ms", "copy_ms", "ipc_wall_ms", "validation_ms", "total_ms")
                if any(value.get(key) is not None for value in process_observers)}
            groups[group]["process_observer_workload"] = {
                key: statistics([value[key] for value in process_observers if value.get(key) is not None])
                for key in ("submitted_jobs", "joined_jobs", "shared_buffer_bytes", "input_copy_bytes")
                if any(value.get(key) is not None for value in process_observers)}
        result["timing"][method] = groups
        temporal = [region for row in rows if row["phase"] == "live" and not row.get("error")
                    for region in row.get("methods", {}).get(method, {}).get("geometry_temporal", [])]
        result["temporal_geometry"][method] = {
            key: statistics([region[key] for region in temporal if region.get(key) is not None])
            for key in ("normal_endpoint_mae_px", "width_endpoint_mae_px", "angle_change_degrees")}
        result["temporal_geometry"][method].update(
            available_region_transitions=sum(bool(region["available"]) for region in temporal),
            unavailable_region_transitions=sum(not region["available"] for region in temporal))
    for baseline, current in comparison_pairs(methods):
        key = current.removeprefix("current_")
        comparisons = [r["comparisons"][key] for r in rows if key in r.get("comparisons", {})]
        differing = [r for r in rows if key in r.get("comparisons", {}) and
                     not r["comparisons"][key]["numeric_exact"]]
        live = [r for r in rows if r["phase"] == "live" and key in r.get("comparisons", {})]
        result["numerical"][key] = dict(compared_frames=len(comparisons),
            numeric_exact_frames=sum(c["numeric_exact"] for c in comparisons),
            bitwise_exact_frames=sum(c["bitwise_exact"] for c in comparisons),
            live_compared_frames=len(live), live_numeric_exact_frames=sum(r["comparisons"][key]["numeric_exact"] for r in live),
            differing_indices=[r["index"] for r in differing],
            noncomparable_alpha_arrays=sum(c["arrays"]["protection_alpha"]["max_abs_difference"] is None
                for item in comparisons for c in item["regions"]),
            alpha_max_abs_difference=max((c["arrays"]["protection_alpha"]["max_abs_difference"] or 0.
                for item in comparisons for c in item["regions"]), default=0.),
            noncomparable_geometry_arrays=sum(check["max_abs_difference"] is None
                for item in comparisons for region in item["regions"] for check in region["geometry"].values()),
            geometry_max_abs_difference=max((check["max_abs_difference"] or 0.
                for item in comparisons for region in item["regions"] for check in region["geometry"].values()), default=0.),
            bbox_mismatch_frames=sum(any(not region["bbox_equal"] for region in item["regions"]) for item in comparisons),
            status_mismatch_frames=sum(any(not region["status_equal"] for region in item["regions"]) for item in comparisons))
    result["same_run_speed"] = {}
    for old, new in comparison_pairs(methods):
        a, b = result["timing"][old]["all_live"]["wall_ms"], result["timing"][new]["all_live"]["wall_ms"]
        result["same_run_speed"][new.removeprefix("current_")] = dict(
            mean_speedup=a["mean"] / b["mean"] if b["mean"] else None,
            p95_speedup=a["p95"] / b["p95"] if b["p95"] else None)
    return result


def save_mismatch(output, index, sample, results):
    """Save local evidence only; never allocate a four-method full-frame cache."""
    arrays = {}
    for method, result in results.items():
        for i, region in enumerate(result.regions):
            if region.bbox is None:
                continue
            x0, y0, x1, y1 = region.bbox
            prefix = method + "__" + str(i)
            arrays[prefix + "__bbox"] = np.asarray(region.bbox, np.int32)
            arrays[prefix + "__input"] = sample.image[y0:y1, x0:x1]
            arrays[prefix + "__alpha"] = region.protection_alpha
    path = Path(output) / "mismatches" / f"{index:05d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return dict(path=path.relative_to(output).as_posix(), sha256=file_hash(path), bytes=path.stat().st_size)


def static_preview(output, index, sample, results, *, methods=METHODS):
    """Small seven-photo reference composites, explicitly outside CPU timing."""
    from experiments.evaluation.evaluate_calibrated import _label, _panel, _write_image
    from experiments.evaluation.evaluate_protection import SceneAdvertisement, normalized_mask
    from white_line.protection_compositing import composite_ad
    ad, coverage = SceneAdvertisement().render(sample, results[methods[0]].regions)
    foreground = normalized_mask(sample.occlusion_mask, sample.image.shape[:2])
    alphas, composites = {}, {}
    for method in methods:
        alpha = np.zeros(sample.image.shape[:2], np.float32)
        for region in results[method].regions:
            if region.bbox is not None:
                x0, y0, x1, y1 = region.bbox
                np.maximum(alpha[y0:y1, x0:x1], region.protection_alpha, out=alpha[y0:y1, x0:x1])
        alphas[method] = alpha
        composites[method] = composite_ad(sample.image, ad, coverage, alpha, foreground)[0]
    panels, comparisons = [], {}
    for old, new in comparison_pairs(methods):
        observer = new.removeprefix("current_")
        difference = np.abs(alphas[old] - alphas[new])
        heat = np.zeros_like(sample.image)
        heat[..., 2] = np.rint(np.clip(difference * 1000., 0., 1.) * 255).astype(np.uint8)
        comparisons[observer] = dict(composite_exact=bool(np.array_equal(composites[old], composites[new])),
            alpha_max_abs_difference=float(difference.max()),
            baseline_composite=array_record(composites[old]), current_composite=array_record(composites[new]))
        labelled = [(observer + " / current original", sample.image),
                    (observer + " / baseline composite", composites[old]),
                    (observer + " / optimized composite", composites[new]),
                    (f"alpha delta x1000 / max {difference.max():.3g}", heat)]
        panels.append(np.hstack([_label(_panel(image, 320, 240), label) for label, image in labelled]))
    relative = Path("preview") / f"{index:05d}.png"
    _write_image(Path(output) / relative, np.vstack(panels))
    return dict(path=relative.as_posix(), sha256=file_hash(Path(output) / relative), comparisons=comparisons)


def run_dataset(name, samples, output, session, *, steady_skip=3, save_mismatches=2, preview_seven=False):
    try:
        return _run_dataset(name, samples, output, session, steady_skip=steady_skip,
                            save_mismatches=save_mismatches, preview_seven=preview_seven)
    finally:
        session.close()


def _run_dataset(name, samples, output, session, *, steady_skip=3, save_mismatches=2, preview_seven=False):
    from experiments.evaluation.evaluate_full_line import geometry_changes
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Refusing to overwrite existing benchmark evidence")
    output.mkdir(parents=True, exist_ok=True)
    rows, execution_index, saved, last_scene, since_cut = [], 0, 0, None, 0
    methods = session.methods
    previous_geometry = {method: {} for method in methods}
    with (output / "frames.jsonl").open("w", encoding="utf-8", newline="\n") as log:
        for index, sample in enumerate(samples):
            if sample.scene_id != last_scene or sample.force_cut:
                since_cut = 0
                previous_geometry = {method: {} for method in methods}
            last_scene = sample.scene_id
            row = dict(index=index, scene_id=sample.scene_id, frame_id=sample.frame_id,
                phase=sample.phase, timestamp_ms=sample.timestamp_ms, frames_after_cut=since_cut,
                input=input_record(sample), source_metadata=jsonable(sample.metadata), methods={}, comparisons={})
            results = {}
            try:
                warmup = session.prepare(sample)
                if warmup is not None:
                    row["warmup"] = warmup
                else:
                    shift = execution_index % len(methods)
                    order = methods[shift:] + methods[:shift]
                    row["execution_order"] = list(order)
                    for method in order:
                        # No copy/hash/validation occurs inside the measured interval.
                        wall, cpu = perf_counter(), process_time()
                        result = session.process(method, sample)
                        cpu_ms, wall_ms = (process_time() - cpu) * 1000., (perf_counter() - wall) * 1000.
                        results[method] = result
                        row["methods"][method] = dict(wall_ms=wall_ms, process_cpu_ms=cpu_ms,
                            pipeline_ms=jsonable(result.timings_ms),
                            observation_workload=observation_workload(result),
                            process_observers=jsonable(result.diagnostics.get("process_observers")),
                            motion=jsonable(result.diagnostics.get("protection_motion", {})))
                        if input_record(sample) != row["input"]:
                            raise ValueError("Algorithm modified shared input: " + method)
                    session.check_profiles()
                    for old, new in comparison_pairs(methods):
                        row["comparisons"][new.removeprefix("current_")] = compare_results(results[old], results[new])
                    for method, result in results.items():
                        row["methods"][method]["outputs"] = output_record(result)
                        geometries = {region.region_id: (None if region.protection_geometry is None else
                            region.protection_geometry.to_dict()) for region in result.regions}
                        motion = None if result.diagnostics.get("reset_reason") else sample.motion_h
                        row["methods"][method]["geometry_temporal"] = [dict(region_id=region_id,
                            **geometry_changes(previous_geometry[method].get(region_id), geometry, motion))
                            for region_id, geometry in geometries.items()]
                        previous_geometry[method] = geometries
                    if not all(c["numeric_exact"] for c in row["comparisons"].values()) and saved < save_mismatches:
                        row["mismatch_cache"] = save_mismatch(output, index, sample, results)
                        saved += 1
                    if preview_seven and name == "seven_static" and sample.phase == "live":
                        row["preview"] = static_preview(output, index, sample, results, methods=methods)
                    execution_index += 1
                if input_record(sample) != row["input"]:
                    raise ValueError("Warmup modified shared input")
            except Exception as error:
                row["error"] = dict(type=type(error).__name__, message=str(error))
                # Partial state after failure must not be scored as a successful stream.
                log.write(canonical(row) + "\n")
                log.flush()
                raise
            log.write(canonical(row) + "\n")
            rows.append(row)
            if sample.phase == "live":
                since_cut += 1
            results.clear()
            if (index + 1) % 30 == 0:
                log.flush()
                print(canonical(dict(dataset=name, frames=index + 1, mismatches=sum(
                    not all(c["numeric_exact"] for c in r["comparisons"].values()) for r in rows))), flush=True)
    report = dict(schema="realtime-ema-dataset-v1", dataset=name, methods=methods,
        summary=summarize(rows, steady_skip=steady_skip, methods=methods), profiles=session.profiles,
        frames_file="frames.jsonl", frames_sha256=file_hash(output / "frames.jsonl"),
        per_scene={scene: summarize([r for r in rows if r["scene_id"] == scene], steady_skip=steady_skip, methods=methods)
                   for scene in dict.fromkeys(r["scene_id"] for r in rows)},
        saved_mismatch_frames=saved)
    previews = [r for r in rows if "preview" in r]
    if previews:
        sections = ["<!doctype html><meta charset='utf-8'><title>Realtime exactness: seven ROI photos</title>",
            "<style>body{font:16px sans-serif;max-width:1320px;margin:auto;background:#eee}img{width:100%;height:auto}section{margin:30px 0}</style>",
            "<h1>Baseline / optimized EMA: seven ROI photos</h1>",
            "<p>Same input, local pixel priors, width and advertisement. Rows: " +
            html.escape(", ".join(new.removeprefix("current_") for _, new in comparison_pairs(methods))) + ". "
            "Right panel is absolute alpha difference amplified 1000 times; black means zero difference. "
            "These crops have no pixel ground truth or full parent context. Foreground protection is only the supplied mask.</p>"]
        for row in previews:
            sections.append("<section><h2>" + html.escape(row["scene_id"]) + "</h2><img loading='lazy' src='" +
                html.escape(row["preview"]["path"]) + "'><pre>" +
                html.escape(canonical({k: dict(composite_exact=v["composite_exact"],
                    alpha_max_abs_difference=v["alpha_max_abs_difference"]) for k, v in row["preview"]["comparisons"].items()})) +
                "</pre></section>")
        (output / "index.html").write_text("\n".join(sections) + "\n", encoding="utf-8", newline="\n")
        report["preview_html"] = dict(path="index.html", sha256=file_hash(output / "index.html"), frames=len(previews))
    (output / "report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = ROOT / "outputs/realtime_baseline_b509909"
    parser.add_argument("--snapshot", type=Path, default=baseline / "source_snapshot")
    parser.add_argument("--snapshot-manifest", type=Path, default=baseline / "snapshot_manifest.json")
    parser.add_argument("--create-snapshot", action="store_true", help="Only stream a source-only Git snapshot; do not benchmark")
    parser.add_argument("--baseline-ref", default="b509909", help="Commit/tag to capture with --create-snapshot")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--observers", nargs="+", choices=("lsd", "profile"), default=["lsd", "profile"],
                        help="Before/after observer pairs; default retains the historical four-method run")
    parser.add_argument("--external-motion", action="store_true",
                        help="Use supplied motion_h for all inputs and disable internal motion estimation; real transforms derive from annotations")
    parser.add_argument("--current-observer-workers", type=int,
                        help="Current implementation only: fixed parent-observer workers; omitted uses its library default")
    parser.add_argument("--current-observer-execution", choices=("thread", "process"), default="thread",
                        help="Current implementation only: persistent parent-observer execution mode (default: thread)")
    parser.add_argument("--start-observers", action="store_true",
                        help="Explicitly start current observers without images before inference timing; record startup time separately. Default includes lazy startup in the first process call")
    parser.add_argument("--current-lsd-backend", choices=("auto", "python", "native"),
                        help="Current LSD only: backend selection; baseline and width warmup remain unchanged")
    parser.add_argument("--suites", nargs="+", choices=("seven", "derived", "real", "holdout", "synthetic"),
                        default=["seven", "derived", "real", "holdout", "synthetic"])
    parser.add_argument("--cases", nargs="+", choices=("parent_rescue", "projection_jitter", "zoom_cut_occlusion"),
                        default=["parent_rescue", "projection_jitter", "zoom_cut_occlusion"])
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--live-frames", type=int, default=30)
    parser.add_argument("--real-warmup-frames", type=int, default=10)
    parser.add_argument("--steady-skip", type=int, default=3)
    parser.add_argument("--save-mismatches", type=int, default=2)
    parser.add_argument("--preview-seven", action="store_true", help="Small seven-photo baseline/current composites and alpha deltas")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument("--real-manifest", type=Path, default=ROOT / "data/calibrated_demo/ts_worldcup.json")
    parser.add_argument("--holdout-manifest", type=Path, default=ROOT / "data/public_holdout_v1/ts_worldcup_holdout.json")
    args = parser.parse_args(argv)
    selected_methods(args.observers)
    if args.create_snapshot:
        manifest = create_snapshot(args.snapshot, args.snapshot_manifest, baseline_ref=args.baseline_ref)
        print(canonical({key: manifest[key] for key in ("repository_commit", "file_count", "total_bytes")}))
        return manifest
    if args.output is None:
        parser.error("--output is required when running a benchmark")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Refusing to overwrite existing benchmark evidence")
    if min(args.steady_skip, args.save_mismatches, args.real_warmup_frames) < 0 or args.opencv_threads < 1:
        raise ValueError("Invalid benchmark counts")
    if args.current_observer_workers is not None and args.current_observer_workers < 1:
        raise ValueError("Current observer workers must be positive")
    current_kwargs = {"observer_execution": args.current_observer_execution}
    if args.current_observer_workers is not None:
        current_kwargs["observer_workers"] = args.current_observer_workers
    if args.current_lsd_backend is not None:
        current_kwargs["observer_options"] = {"backend": args.current_lsd_backend}
    manifest = verify_snapshot(args.snapshot, args.snapshot_manifest)
    package = load_snapshot_package(args.snapshot)
    # Historical scene modules may have moved; only the declared relocation
    # substitutions are accepted, while their complete remaining bytes must match.
    shared_scene_sources = verify_shared_scene_sources(args.snapshot, manifest)
    from experiments.evaluation.evaluate_refined import runtime_metadata
    from experiments.scenes.full_line_scenes import iter_full_line_sequence, iter_real_full_line_frames, iter_seven_full_line_frames
    cv2.setNumThreads(args.opencv_threads)
    native_backend = native_backend_record(args.current_lsd_backend if "lsd" in args.observers else "python")
    start_sources = execution_sources()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(schema="realtime-ema-benchmark-v1", created_utc=datetime.now(timezone.utc).isoformat(),
        settings=jsonable(vars(args)), source=dict(baseline_commit=manifest["repository_commit"],
            baseline_manifest_sha256=file_hash(args.snapshot_manifest),
            baseline_snapshot=str(args.snapshot.resolve()), baseline_package_alias=package.__name__,
            current_source_sha256=start_sources, current_native_backend=native_backend,
            shared_scene_sources=shared_scene_sources,
            excluded_unimported_gpu_sources=EXCLUDED_GPU_SOURCES), runtime=runtime_metadata(),
        numerical_baseline=dict(observers=args.observers, tracking="ema", comparison="same observer before/after only",
            thresholds_or_tracking_tuning=False, primary_criterion="numeric exact, plus stricter byte-exact output checks",
            current_only_constructor_options=current_kwargs,
            shared_width_provider="snapshot frozen full_line_v1 warmup; same complete immutable profile loaded separately into each selected method",
            warmup_not_a_test_of_current_width_gate=True),
        timing_definition=dict(unit="milliseconds", timed="independent CPU segmenter process call, including its own motion/projection/observation/tracking/local raster and any observer shared-buffer copies/IPC",
            excluded="input generation/decode, width warmup/freeze/load, validation/hashes, mismatch encoding, renderer/renderer IPC/GPU/video I/O; explicit observer prestart only when --start-observers is supplied",
            process_cpu_scope="process_cpu_ms is caller-process CPU time, including its threads but excluding child observer-process CPU; wall_ms includes the complete synchronous module call",
            observer_startup=("Current start_observers() called without images before each session's inference; startup wall_ms/info recorded in dataset profiles and excluded from process timing" if args.start_observers else
                              "No explicit prestart; lazy observer startup remains inside its first process call. Direct-prior warmup calls are reported separately"),
            order="rotate all selected methods one position each executed input frame, including direct warmup",
            main="all live frames, first call and cut reacquisition retained",
            steady=f"also report live frames after first {args.steady_skip} frames per scene or forced cut",
            inherited_note="All methods share the process/native-library environment but own separate algorithm state; output hashing between calls is outside measured intervals.",
            motion_mode=("externally_supplied_transforms_no_internal_estimation" if args.external_motion else
                         "historical_mode_real_footage_estimates_image_motion"),
            external_motion_caveat=("Real footage uses H_t @ inverse(H_previous) from published annotations; these transforms are not independent motion evidence. Initial/reset frames need no motion estimate." if args.external_motion else None),
            observation_workload="Completed parent diagnostics read outside timing; old baseline pixel counts are unavailable if it did not record actual tile shapes. Observer subtimers sum parent task durations; they are not wall time under parallel observation or an exhaustive partition. pipeline_ms.block_observation is elapsed wall time.",
            temporal_metrics="Finite protection geometry aligned with sample motion_h, scored after timing. Missing transforms, reset frames and unavailable targets are unscored; real annotation transforms are not independent motion evidence."),
        input_manifests={str(p.resolve()): file_hash(p) for p in (ROOT / "data/protection_demo/seven_roi_priors.json",
                          args.real_manifest, args.holdout_manifest)}, datasets={})
    (args.output / "execution_start.json").write_text(json.dumps(jsonable(metadata), indent=2) + "\n", encoding="utf-8", newline="\n")
    jobs = []
    if "seven" in args.suites:
        jobs.append(("seven_static", iter_seven_full_line_frames(derived=False)))
    if "derived" in args.suites:
        jobs.append(("seven_derived", iter_seven_full_line_frames(warmup_frames=args.warmup_frames,
            live_frames=args.live_frames, fps=args.fps, seed=args.seed)))
    if "real" in args.suites:
        jobs.append(("ts_worldcup", iter_real_full_line_frames(args.real_manifest, warmup_frames=args.real_warmup_frames)))
    if "holdout" in args.suites:
        jobs.append(("public_holdout", iter_real_full_line_frames(args.holdout_manifest, warmup_frames=args.real_warmup_frames)))
    if "synthetic" in args.suites:
        jobs += [("synthetic_" + case, iter_full_line_sequence(case, warmup_frames=args.warmup_frames,
            live_frames=args.live_frames, shape=(args.height, args.width), fps=args.fps, seed=args.seed)) for case in args.cases]
    for name, samples in jobs:
        report = run_dataset(name, samples, args.output / name, ComparedSession(package.__name__,
            observers=args.observers, external_motion=args.external_motion, current_kwargs=current_kwargs,
            start_observers=args.start_observers),
            steady_skip=args.steady_skip, save_mismatches=args.save_mismatches, preview_seven=args.preview_seven)
        metadata["datasets"][name] = dict(report_path=f"{name}/report.json",
            report_sha256=file_hash(args.output / name / "report.json"), summary=report["summary"])
        print(canonical(dict(dataset=name, summary=report["summary"])), flush=True)
        if execution_sources() != start_sources:
            raise ValueError("Execution source changed during benchmark")
        verify_native_backend(native_backend)
    verify_snapshot(args.snapshot, args.snapshot_manifest)
    if file_hash(args.snapshot_manifest) != metadata["source"]["baseline_manifest_sha256"]:
        raise ValueError("Baseline manifest changed during benchmark")
    if any(file_hash(path) != digest for path, digest in metadata["input_manifests"].items()):
        raise ValueError("Input manifest changed during benchmark")
    verify_native_backend(native_backend)
    metadata["source"].update(current_source_sha256_at_end=execution_sources(),
        current_native_backend_files_at_end={key: {**value, "sha256": file_hash(value["path"])
            if value["sha256"] is not None else None} for key, value in native_backend["files"].items()},
        baseline_loaded_modules=loaded_package_sources(package.__name__, args.snapshot),
        current_loaded_modules=loaded_package_sources("white_line", ROOT))
    if any(v["path"] not in start_sources for v in metadata["source"]["current_loaded_modules"].values()):
        raise ValueError("An imported current package dependency was excluded from execution sources")
    metadata["status"] = ("exact" if all(s["summary"]["numerical"][kind]["numeric_exact_frames"] ==
        s["summary"]["numerical"][kind]["compared_frames"] for s in metadata["datasets"].values()
        for kind in args.observers) else "numeric_differences")
    (args.output / "report.json").write_text(json.dumps(jsonable(metadata), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return metadata


if __name__ == "__main__":
    main()
