"""Verify exact protection composites, GT provenance, temporal scores and media."""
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation.evaluate_protection import (GT_FIELDS, METHODS, _summary, aligned_output_metrics,
                                           protection_metrics)
from white_line.protection_compositing import composite_ad


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []

    def handle_starttag(self, tag, attrs):
        self.paths += [value for name, value in attrs if name in ("href", "src") and value]


def _path(root, value):
    path = (root / value).resolve()
    if root not in path.parents or not path.is_file():
        raise ValueError(f"Missing or escaping artifact: {value}")
    return path


def _read(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode: {path}")
    return image


def _same(actual, expected, location="record"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError(f"Different keys at {location}")
        for key in expected:
            _same(actual[key], expected[key], location + "." + key)
    elif isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            raise ValueError(f"Different sequence at {location}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            _same(left, right, location + f"[{index}]")
    elif isinstance(expected, (float, np.floating)):
        if not isinstance(actual, (int, float)) or not np.isfinite(actual) or not np.isclose(actual, expected, rtol=1e-6, atol=1e-7):
            raise ValueError(f"Different number at {location}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"Different value at {location}")


def _numeric_hash(report):
    value = {"frames": report["frames"], "summary": report["summary"]}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _verify_reporting_correction(output, report):
    correction = report.get("reporting_correction")
    if correction is None:
        return None
    if correction.get("kind") != "motion_provenance_metadata_only":
        raise ValueError("Unknown reporting correction")
    original_path = _path(output, correction["execution_report_path"])
    original_raw = original_path.read_bytes()
    if hashlib.sha256(original_raw).hexdigest() != correction["execution_report_sha256"]:
        raise ValueError("Original execution report changed")
    original = json.loads(original_raw)
    allowed = {"notes", "motion_provenance", "reporting_source_hash", "reporting_correction", "execution_source_snapshots"}
    _same({key: value for key, value in report.items() if key not in allowed},
          {key: value for key, value in original.items() if key not in allowed}, "unchanged execution payload")
    if _numeric_hash(report) != correction["numeric_payload_sha256"] or _numeric_hash(original) != correction["numeric_payload_sha256"]:
        raise ValueError("Numerical outputs/timing/frame payload changed during reporting correction")
    audit_path = _path(output, correction["execution_audit_path"])
    audit_raw = audit_path.read_bytes()
    if hashlib.sha256(audit_raw).hexdigest() != correction["execution_audit_sha256"]:
        raise ValueError("Original full audit changed")
    original_audit = json.loads(audit_raw)
    if original_audit["status"] != "passed" or original_audit["report_sha256"] != correction["execution_report_sha256"]:
        raise ValueError("Original full audit does not cover the original execution report")
    for relative, digest in report["reporting_source_hash"].items():
        source = (PROJECT_ROOT / relative).resolve()
        if PROJECT_ROOT not in source.parents or hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Reporting source changed: {relative}")
    return original_audit


def audit(output, *, metadata_only=False):
    output = Path(output).resolve()
    path = output / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if report["schema_version"] != "protection-comparison-v1" or tuple(report["methods"]) != METHODS:
        raise ValueError("Unexpected protection comparison schema/methods")
    original_audit = _verify_reporting_correction(output, report)
    for relative, expected in report["source_sha256"].items():
        source = (PROJECT_ROOT / relative).resolve()
        if PROJECT_ROOT not in source.parents:
            raise ValueError(f"Source escapes project: {relative}")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            snapshot = report.get("execution_source_snapshots", {}).get(relative)
            if original_audit is None or snapshot is None or snapshot["sha256"] != expected:
                raise ValueError(f"Execution source changed without verified snapshot: {relative}")
            captured = (output / snapshot["path"]).resolve()
            if PROJECT_ROOT not in captured.parents or hashlib.sha256(captured.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Execution source snapshot changed: {relative}")
    frozen = PROJECT_ROOT / "white_line" / "baselines" / "calibrated_v1"
    frozen_manifest = json.loads((frozen / "SNAPSHOT.json").read_text(encoding="utf-8"))
    frozen_files = frozen_manifest.get("sha256", frozen_manifest.get("files"))
    for relative, expected in frozen_files.items():
        if hashlib.sha256(_path(frozen, relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen baseline changed: {relative}")
    if metadata_only:
        if original_audit is None:
            raise ValueError("Metadata-only audit requires a previously passed full numeric audit")
        result = {**original_audit, "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "audit_mode": "metadata_only_after_archived_full_numeric_audit",
                  "numeric_artifacts_reaudited": False,
                  "execution_audit_path": report["reporting_correction"]["execution_audit_path"],
                  "execution_audit_sha256": report["reporting_correction"]["execution_audit_sha256"],
                  "numeric_payload_sha256": report["reporting_correction"]["numeric_payload_sha256"],
                  "reporting_correction_checks": ["original execution report hash", "archived successful full audit hash",
                       "execution source snapshot hash", "current reporting source hashes", "unchanged frames/metrics/timings", "metadata-only allowed keys"]}
        (output / "artifact_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
        return result
    previous_scene, previous, reset = None, {}, False
    successful, failed, ground_truth_frames = 0, 0, 0
    for row in report["frames"]:
        image = _read(_path(output, row["artifacts"]["input"]))
        if image.dtype != np.uint8 or image.shape[1::-1] != tuple(row["image_size"]):
            raise ValueError("Input image dtype/dimensions differ")
        if hashlib.sha256(image.tobytes()).hexdigest() != row["decoded_bgr_sha256"]:
            raise ValueError("Decoded input pixels changed")
        exact_row = json.loads((output / "frames" / f'{row["index"]:05d}' / "result.json").read_text(encoding="utf-8"))
        _same(row, exact_row, "per-frame JSON")
        if row["failed"]:
            failed += 1
            reset, previous = True, {}
            previous_scene = row["scene_id"]
            continue
        successful += 1
        if [item["region_id"] for item in row["regions"]] != ["center_midline", "left_penalty_front", "right_penalty_front"]:
            raise ValueError("Stable target identities were lost")
        cut = reset or row["force_cut"] or previous_scene != row["scene_id"]
        if cut:
            previous = {}
        with np.load(_path(output, row["artifacts"]["arrays"]), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        has_truth = "gt__paint_gt" in arrays
        if bool(row["has_pixel_truth"]) != has_truth:
            raise ValueError("Pixel truth provenance disagrees with saved arrays")
        ground_truth_frames += has_truth
        sample = SimpleNamespace(valid_mask=arrays["valid_mask"])
        for name in GT_FIELDS:
            setattr(sample, name, arrays.get("gt__" + name))
        for method in METHODS:
            alpha = arrays["alpha__" + method]
            if (alpha.dtype != np.float32 or alpha.shape != image.shape[:2]
                    or not np.isfinite(alpha).all() or np.any(alpha < 0) or np.any(alpha > 1)):
                raise ValueError("Protection must be finite float32 full-frame alpha in [0,1]")
            encoded = _read(_path(output, row["artifacts"][method + "_alpha"]))
            if encoded.dtype != np.uint16 or not np.array_equal(encoded, np.rint(alpha * 65535).astype(np.uint16)):
                raise ValueError("Alpha PNG differs from exact float32 array")
            composite, effective = composite_ad(image, arrays["ad_bgr"], arrays["ad_alpha"], alpha, arrays["foreground_alpha"])
            if not np.array_equal(composite, arrays["composite__" + method]) or not np.array_equal(effective, arrays["effective__" + method]):
                raise ValueError("Saved pixels differ from actual protection-compositing formula")
            metrics = protection_metrics(alpha, effective, arrays["ad_alpha"], image, composite, sample)
            _same(row["methods"][method]["metrics"], metrics, method + ".metrics")
            current = {"alpha": alpha, "composite": composite, "original": image,
                       "ad_alpha": arrays["ad_alpha"], "valid": arrays["valid_mask"]}
            temporal = aligned_output_metrics(previous.get(method), current, None if cut else row["motion_h"])
            _same(row["methods"][method]["temporal"], temporal, method + ".temporal")
            previous[method] = current
        previous_scene, reset = row["scene_id"], False
    _same(report["summary"], _summary(report["frames"]), "summary")
    local = set()
    for html_file in (output / "index.html", output / "review" / "index.html"):
        if not html_file.is_file():
            continue
        parser = Links()
        parser.feed(html_file.read_text(encoding="utf-8"))
        for value in parser.paths:
            parsed = urlparse(value)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            absolute = (html_file.parent / unquote(parsed.path)).resolve()
            if output not in absolute.parents or not absolute.is_file():
                raise ValueError(f"Missing or escaping HTML dependency: {value}")
            local.add(absolute)
    video_path = output / "comparison.mp4"
    count = 0
    if video_path.is_file():
        video = cv2.VideoCapture(str(video_path))
        try:
            if not video.isOpened():
                raise ValueError("Cannot open comparison video")
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if frame.shape != (720, 1280, 3):
                    raise ValueError("Unexpected video dimensions")
                count += 1
        finally:
            video.release()
        if count != successful:
            raise ValueError("Decoded video count does not equal successful frames")
    result = {"status": "passed", "report_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_files": len(report["source_sha256"]), "frozen_files": len(frozen_files),
              "successful_frames": successful, "failed_frames": failed,
              "ground_truth_frames": ground_truth_frames, "decoded_video_frames": count,
              "local_html_links": len(local),
              "checks": ["source and frozen SHA-256", "input pixel hashes", "exact float32 alpha/uint16 PNG",
                         "actual compositor output and foreground union", "GT metrics recomputation/no-GT separation",
                         "motion-aligned alpha/composite metrics", "missing/failure counters and summaries",
                         "per-frame JSON", "HTML local links", "complete video decode"]}
    (output / "artifact_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--metadata-only", action="store_true", help="Verify a documented metadata correction against its archived full audit")
    args = parser.parse_args(argv)
    for root in args.outputs:
        targets = [root]
        if not (root / "report.json").is_file() and (root / "summary.json").is_file():
            summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            targets = [root / row["dataset"] for row in summary["datasets"]]
        results = []
        for target in targets:
            result = audit(target, metadata_only=args.metadata_only)
            results.append({"output": str(target), **result})
            print(json.dumps(results[-1], indent=2))
        if targets != [root]:
            (root / "artifact_checks.json").write_text(json.dumps({"status": "passed", "datasets": results}, indent=2) + "\n",
                                                        encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
