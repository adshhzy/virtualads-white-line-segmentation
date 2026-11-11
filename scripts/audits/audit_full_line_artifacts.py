"""Read-only verification of sparse full-line artifacts; writes only audit JSON.

Exact composite/GT metrics are recomputed for saved checkpoints. All numeric
records, width invariants, geometry changes and summaries are checked. Uncached
pixel pairs are explicitly outside the numeric pixel audit scope.
"""
from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluation.evaluate_full_line import (METHODS, geometry_changes, geometry_truth_error,
                                         sha256, summarize)
from experiments.evaluation.evaluate_protection import GT_FIELDS, aligned_output_metrics, protection_metrics
from white_line.protection_compositing import composite_ad


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        self.paths += [value for key, value in attrs if key in ("href", "src") and value]


def same(actual, expected, location="record"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Different keys: {location}")
        for key in expected:
            same(actual[key], expected[key], location + "." + key)
    elif isinstance(expected, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(actual) != len(expected):
            raise ValueError(f"Different sequence: {location}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            same(left, right, f"{location}[{index}]")
    elif isinstance(expected, (float, np.floating)):
        if not isinstance(actual, (int, float)) or not np.isfinite(actual) or not np.isclose(actual, expected, rtol=1e-6, atol=1e-7):
            raise ValueError(f"Different numeric value: {location}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"Different value: {location}")


def safe_path(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"Missing or escaping artifact: {relative}")
    return path


def read_image(path):
    value = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if value is None:
        raise ValueError(f"Cannot decode {path}")
    return value


def execution_source_root(report, output, source_root=None):
    """Resolve a complete hash-verified execution tree; never skip changed code.

    A release can retain its execution bytes beside the dataset directories so
    later algorithm changes do not invalidate an otherwise reproducible audit.
    Explicit overrides are strict and never silently fall back to another tree.
    """
    candidates = [Path(source_root).resolve()] if source_root is not None else [
        ROOT, output / "source_snapshot", output.parent / "source_snapshot"]
    failures = []
    for candidate in dict.fromkeys(path.resolve() for path in candidates):
        try:
            for relative, digest in report["source_sha256"].items():
                if sha256(safe_path(candidate, relative)) != digest:
                    raise ValueError(f"Execution source changed: {relative}")
            return candidate
        except (ValueError, OSError) as error:
            failures.append(f"{candidate}: {error}")
    raise ValueError("No complete hash-verified execution source tree: " + "; ".join(failures))


def audit(output, *, source_root=None):
    output = Path(output).resolve()
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["schema_version"] != "full-line-comparison-v1" or tuple(report["methods"]) != METHODS:
        raise ValueError("Unexpected full-line schema/methods")
    same(report["source_sha256"], report["source_sha256_at_end"], "execution source start/end")
    verified_source_root = execution_source_root(report, output, source_root)
    frozen = verified_source_root / "white_line/baselines/protection_v1"
    snapshot = json.loads((frozen / "SNAPSHOT.json").read_text(encoding="utf-8"))
    if snapshot["source_commit"] != report["baseline_commit"]:
        raise ValueError("Frozen baseline commit differs")
    for relative, digest in snapshot["files"].items():
        if sha256(safe_path(frozen, relative)) != digest:
            raise ValueError(f"Frozen baseline bytes changed: {relative}")
    previous_geometry, previous_pixels = {}, {}
    session = None
    cached = successful_live = failed = truth_frames = temporal_pixel_pairs = 0
    geometry_checks = width_checks = 0
    live_seen = set()
    for expected_index, row in enumerate(report["frames"]):
        if row["index"] != expected_index:
            raise ValueError("Frame index order differs")
        exact = json.loads(safe_path(output, f'frames/{row["index"]:05d}/result.json').read_text(encoding="utf-8"))
        same(row, exact, "frame JSON")
        if len(row["decoded_bgr_sha256"]) != 64:
            raise ValueError("Missing input pixel hash")
        current_session = row["width_session_id"]
        if current_session != session or row["force_cut"] or row.get("live_index_in_session") == 0:
            previous_geometry, previous_pixels = {}, {}
        session = current_session
        if row["failed"]:
            failed += 1
            previous_geometry, previous_pixels = {}, {}
            continue
        if row["phase"] == "warmup":
            if session in live_seen:
                raise ValueError("Warmup occurs after live in same frozen width session")
            if row["artifacts"] or any("metrics" in value for value in row["methods"].values()):
                raise ValueError("Warmup was scored or rendered as live")
            previous_geometry, previous_pixels = {}, {}
            continue
        if row["phase"] != "live":
            raise ValueError("Unknown phase")
        live_seen.add(session)
        successful_live += 1
        truth_frames += bool(row["has_pixel_truth"])
        if set(row["method_execution_order"]) != set(METHODS):
            raise ValueError("Not every method was independently executed")
        if row["metadata"].get("kind") == "real_contiguous_broadcast_frames" and row["algorithm_motion_source"] != "independently_estimated_per_method":
            raise ValueError("TS algorithm motion was not explicitly independent")
        sample = SimpleNamespace(metadata=row["metadata"])
        next_geometry = {}
        for method in METHODS:
            values = row["methods"][method]
            if values["process_ms"] < 0 or not np.isfinite(values["process_ms"]):
                raise ValueError("Invalid live process timing")
            if not row["has_pixel_truth"] and values["metrics"]["ground_truth"] is not None:
                raise ValueError("No-GT photo/video was scored as accuracy")
            for region in values["regions"]:
                key = (method, region["region_id"])
                expected = geometry_changes(previous_geometry.get(key), region["geometry"], row["motion_h"])
                same(region["temporal_geometry"], expected, "geometry temporal")
                same(region["geometry_truth"], geometry_truth_error(region["geometry"], region["region_id"], sample), "geometry truth")
                geometry_checks += 1
                if region["bbox"] is not None and method != "protection_v1":
                    if region["projected_width_max_abs_difference_px"] != 0 or region["projected_widths_px"] != region["output_widths_px"]:
                        raise ValueError("Fixed projected endpoint width invariant violated")
                    width_checks += 1
                next_geometry[key] = region["geometry"]
        previous_geometry = next_geometry
        if not row["artifacts"].get("arrays"):
            previous_pixels = {}
            continue
        cached += 1
        image_path = safe_path(output, row["artifacts"]["input"])
        if sha256(image_path) != row["input_png_sha256"]:
            raise ValueError("Checkpoint input file hash differs")
        image = read_image(image_path)
        if image.dtype != np.uint8 or image.shape[1::-1] != tuple(row["image_size"]):
            raise ValueError("Input dtype/dimensions differ")
        if hashlib.sha256(image.tobytes()).hexdigest() != row["decoded_bgr_sha256"]:
            raise ValueError("Checkpoint input pixel hash differs")
        array_path = safe_path(output, row["artifacts"]["arrays"])
        if sha256(array_path) != row["npz_sha256"]:
            raise ValueError("Checkpoint NPZ hash differs")
        with np.load(array_path, allow_pickle=False) as data:
            sample = SimpleNamespace(valid_mask=data["valid_mask"], **{key: data["gt__" + key] if "gt__" + key in data else None for key in GT_FIELDS})
            if (sample.paint_gt is not None) != row["has_pixel_truth"]:
                raise ValueError("Checkpoint GT presence differs")
            next_pixels = {}
            for method in METHODS:
                alpha = data["alpha__" + method]
                if alpha.dtype != np.float32 or alpha.shape != image.shape[:2] or not np.isfinite(alpha).all() or np.min(alpha) < 0 or np.max(alpha) > 1:
                    raise ValueError("Invalid alpha checkpoint")
                composite, effective = composite_ad(image, data["ad_bgr"], data["ad_alpha"], alpha, data["foreground_alpha"])
                if not np.array_equal(composite, data["composite__" + method]) or not np.array_equal(effective, data["effective__" + method]):
                    raise ValueError("Saved composite/effective ad opacity differs")
                same(row["methods"][method]["metrics"], protection_metrics(alpha, effective, data["ad_alpha"], image, composite, sample), "pixel metrics")
                current = {"alpha": alpha, "composite": composite, "original": image, "ad_alpha": data["ad_alpha"], "valid": data["valid_mask"]}
                if method in previous_pixels:
                    same(row["methods"][method]["temporal"], aligned_output_metrics(previous_pixels[method], current, row["motion_h"]), "consecutive cached pixel temporal")
                    temporal_pixel_pairs += 1
                next_pixels[method] = current
            previous_pixels = next_pixels
    same(report["summary"], summarize(report["frames"]), "all-frame summary")
    for session, profile in report["width_profiles"].items():
        if profile["warmup_frames"] != sum(row["width_session_id"] == session and row["phase"] == "warmup" for row in report["frames"]):
            raise ValueError("Warmup lifecycle count differs")
        if session in live_seen and profile["mode"] == "world_width_warmup" and profile["profile"] is None:
            raise ValueError("World live frames lack frozen width profile")
        if profile["units"] == "normalized_pitch_chart" and profile["profile"] and profile["profile"].get("widths_m") is not None:
            raise ValueError("Normalized TS chart labelled physical metres")
    links = 0
    for path in output.rglob("*.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        for value in parser.paths:
            parsed = urlparse(value)
            if not parsed.scheme and not value.startswith("#"):
                safe_path(output, (path.parent / unquote(parsed.path)).resolve().relative_to(output))
                links += 1
        if path.parent.name == "review" and any(value.endswith((".npz", "input.png")) for value in parser.paths):
            raise ValueError("Curated review links the full-resolution cache")
    video_count = None
    video_path = output / "comparison.mp4"
    if video_path.is_file():
        capture = cv2.VideoCapture(str(video_path))
        video_count = 0
        while capture.read()[0]:
            video_count += 1
        capture.release()
        if video_count != successful_live:
            raise ValueError(f"Video count {video_count} != successful live count {successful_live}")
    result = {"status": "passed", "report_sha256": sha256(report_path), "audit_script_sha256": sha256(__file__),
              "execution_source_root": str(verified_source_root),
              "execution_source_mode": "current_workspace" if verified_source_root == ROOT else "hash_verified_archived_or_explicit_tree",
              "execution_source_files_verified": len(report["source_sha256"]),
              "frames": len(report["frames"]), "successful_live_frames": successful_live, "failed_frames": failed,
              "warmup_frames": report["summary"]["warmup_frames"], "cached_pixel_frames_verified": cached,
              "uncached_live_pixel_frames_not_recomputed": successful_live - cached, "ground_truth_live_frames": truth_frames,
              "consecutive_cached_temporal_method_pairs_verified": temporal_pixel_pairs, "geometry_records_verified": geometry_checks,
              "fixed_projected_width_invariants_verified": width_checks, "frozen_source_files_verified": len(snapshot["files"]),
              "video_live_frames_decoded": video_count, "html_dependencies_verified": links,
              "scope": "All records, source hashes, frozen baseline bytes, lifecycle/width invariants, geometry metrics and summary; exact composites/GT metrics only saved checkpoints; pixel temporal only consecutive cached pairs."}
    (output / "artifact_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-root", type=Path, help="Strict override for a complete execution source tree; every recorded file hash must match")
    args = parser.parse_args(argv)
    directories = [args.output] if (args.output / "report.json").is_file() else sorted(path.parent for path in args.output.glob("*/report.json"))
    if not directories:
        parser.error("No report.json found")
    for directory in directories:
        print(json.dumps({"output": str(directory), **audit(directory, source_root=args.source_root)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
