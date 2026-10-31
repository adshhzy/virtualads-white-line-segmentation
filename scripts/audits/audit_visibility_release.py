"""Verify saved comparison evidence without changing masks or rerunning inference.

Use on a complete local run before curating the smaller repository artifact set.
The curated Git copy intentionally omits some raw frame caches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.release.collect_repository_artifacts import document_links, local_target


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_file(root, relative):
    path = (root / str(relative).replace("\\", "/")).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or escaping artifact: {relative}")
    return path


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_image(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)


def audit(directory, previous=None):
    directory = directory.resolve()
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    for relative, expected in report["source_sha256"].items():
        if digest(resolve_file(ROOT, relative)) != expected:
            raise ValueError(f"Report source mismatch: {relative}")
    frozen = []
    for name in ("stage12", "soft_v2", "weak_v3"):
        base = ROOT / "white_line" / "baselines" / name
        manifest = json.loads((base / "SNAPSHOT.json").read_text(encoding="utf-8"))
        for relative, expected in manifest["sha256"].items():
            if digest(resolve_file(base, relative)) != expected:
                raise ValueError(f"Frozen source mismatch: {name}/{relative}")
        frozen.append(name)
    frame_records, mask_files, confidence_files = 0, 0, 0
    geometry_differences = {}
    for run_name, run in report["runs"].items():
        expected_methods = {"frozen_stage12", "frozen_soft_v2", "frozen_weak_v3", "new_soft", "new_robust", "new_soft_spatial"}
        if set(run["methods"]) != expected_methods:
            raise ValueError(f"Missing comparison method: {run_name}")
        expected_frames = report["datasets"][run_name.rsplit("/", 1)[0]]["frame_count"]
        method_rows = {}
        for method, metadata in run["methods"].items():
            records = rows(resolve_file(directory, metadata["frames_jsonl"]))
            if len(records) != expected_frames:
                raise ValueError(f"Incomplete frame records: {run_name}/{method}")
            method_rows[method] = records
            for row in records:
                frame_records += 1
                paths = row["paths"]
                visible = read_image(resolve_file(directory, paths["visible_mask"]))
                band = read_image(resolve_file(directory, paths["geometry_band"]))
                for mask in (visible, band):
                    if mask is None or mask.dtype != np.uint8 or mask.ndim != 2 or not np.all((mask == 0) | (mask == 255)):
                        raise ValueError(f"Invalid binary mask: {run_name}/{method}/{row['frame_id']}")
                if visible.shape != band.shape or cv2.countNonZero(visible) != row["output_visible_pixels"]:
                    raise ValueError("Mask shape/count does not match recorded evidence")
                mask_files += 2
                encoded = None
                if paths.get("confidence_u16"):
                    encoded = read_image(resolve_file(directory, paths["confidence_u16"]))
                    if encoded is None or encoded.shape != visible.shape or encoded.dtype != np.uint16:
                        raise ValueError("Invalid encoded confidence")
                    confidence_files += 1
                if paths.get("confidence_float32"):
                    confidence = np.load(resolve_file(directory, paths["confidence_float32"]), allow_pickle=False)
                    if (confidence.shape != visible.shape or confidence.dtype != np.float32
                            or not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1))):
                        raise ValueError("Invalid float confidence")
                    if encoded is not None and not np.array_equal(encoded, np.rint(confidence * 65535).astype(np.uint16)):
                        raise ValueError("Float and encoded confidence disagree")
        reference = method_rows["frozen_weak_v3"]
        geometry_differences[run_name] = {}
        for method, records in method_rows.items():
            if len(records) != len(reference):
                raise ValueError("Methods did not see the same number of frames")
            differences = 0
            for old, new in zip(reference, records):
                if (old["frame_id"], old["source_pixel_sha256"]) != (new["frame_id"], new["source_pixel_sha256"]):
                    raise ValueError("Methods did not see identical input pixels")
                a = resolve_file(directory, old["paths"]["geometry_band"])
                b = resolve_file(directory, new["paths"]["geometry_band"])
                differences += old["geometry"] != new["geometry"] or digest(a) != digest(b)
            geometry_differences[run_name][method] = int(differences)
        if any(geometry_differences[run_name][method] for method in ("new_soft", "new_robust", "new_soft_spatial")):
            raise ValueError(f"Current geometry unexpectedly changed relative to v3: {run_name}")
        if run_name == "static/auto":
            for baseline, current in zip(reference, method_rows["new_soft"]):
                for key in ("visible_mask", "confidence_u16"):
                    if digest(resolve_file(directory, baseline["paths"][key])) != digest(resolve_file(directory, current["paths"][key])):
                        raise ValueError("Default cold-start appearance changed relative to frozen v3")
    previous_static = None
    if previous is not None and "static/auto" in report["runs"]:
        previous = previous.resolve()
        old_report = json.loads((previous / "report.json").read_text(encoding="utf-8"))
        old_metadata = old_report["runs"]["static/auto"]["methods"]["new_soft"]
        new_metadata = report["runs"]["static/auto"]["methods"]["frozen_weak_v3"]
        old_rows = rows(resolve_file(previous, old_metadata["frames_jsonl"]))
        new_rows = rows(resolve_file(directory, new_metadata["frames_jsonl"]))
        if len(old_rows) != len(new_rows):
            raise ValueError("Static baseline frame counts differ")
        for old, new in zip(old_rows, new_rows):
            if old["source_pixel_sha256"] != new["source_pixel_sha256"]:
                raise ValueError("Original static inputs changed")
            for key in ("visible_mask", "geometry_band"):
                if digest(resolve_file(previous, old["paths"][key])) != digest(resolve_file(directory, new["paths"][key])):
                    raise ValueError(f"Frozen v3 differs from published v3: {key}")
        previous_static = {"images": len(old_rows), "visible_and_geometry_png_bytes_identical": True}
    videos = []
    for run_name, run in report["runs"].items():
        if not run.get("comparison_video"):
            continue
        path = resolve_file(directory, "previews/" + run_name + "/comparison.mp4")
        expected = len(rows(resolve_file(directory, next(iter(run["methods"].values()))["frames_jsonl"])))
        capture = cv2.VideoCapture(str(path))
        count, shape = 0, None
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                shape = list(frame.shape[:2]) if shape is None else shape
                if list(frame.shape[:2]) != shape:
                    raise ValueError("Video dimensions changed")
                count += 1
        finally:
            capture.release()
        if count != expected:
            raise ValueError(f"Video frame count {count} != {expected}: {path}")
        videos.append({"path": path.relative_to(directory).as_posix(), "frames": count, "shape": shape})
    links = 0
    for page in directory.rglob("*.html"):
        for link in document_links(page):
            target = local_target(ROOT, page, link)
            if target is not None:
                if not target.is_file():
                    raise ValueError(f"Broken report link: {page}: {link}")
                links += 1
    return dict(all_sources_match_current=True, frozen_snapshots_verified=frozen,
                frame_records=frame_records, binary_masks_checked=mask_files,
                confidence_records_checked=confidence_files, html_local_links_checked=links,
                geometry_differences_vs_v3=geometry_differences, videos=videos,
                published_v3_static_equivalence=previous_static)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--previous-v3", type=Path)
    args = parser.parse_args()
    result = audit(args.directory, args.previous_v3)
    (args.directory / "artifact_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
