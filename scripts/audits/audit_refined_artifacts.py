"""Verify refined comparisons without rerunning segmentation or changing media."""
from __future__ import annotations

import argparse
import hashlib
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

from scripts.audits.audit_full_line_artifacts import Links, execution_source_root, read_image, safe_path, same
from experiments.evaluation.evaluate_refined import geometry_score, summary
from experiments.evaluation.evaluate_full_line import geometry_changes, sha256
from experiments.evaluation.evaluate_protection import GT_FIELDS, aligned_output_metrics, protection_metrics
from white_line.protection_compositing import composite_ad


def audit(output, *, source_root=None):
    output = Path(output).resolve()
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["schema_version"] != "refined-comparison-v1":
        raise ValueError("Unexpected refined schema")
    same(report["source_sha256"], report["source_sha256_at_end"], "source start/end")
    verified_root = execution_source_root(report, output, source_root)
    frozen_counts = {}
    for baseline in ("protection_v1", "full_line_v1"):
        folder = verified_root / "white_line/baselines" / baseline
        manifest = json.loads((folder / "SNAPSHOT.json").read_text(encoding="utf-8"))
        for relative, digest in manifest["files"].items():
            if sha256(safe_path(folder, relative)) != digest:
                raise ValueError("Frozen bytes differ: " + baseline + "/" + relative)
        frozen_counts[baseline] = len(manifest["files"])
    cached = successful = failures = widths = geometry_count = temporal_pairs = 0
    prior_geometry, prior_pixels = {}, {}
    methods = tuple(report["methods"])
    for index, row in enumerate(report["frames"]):
        if row["index"] != index:
            raise ValueError("Unexpected frame ordering")
        exact = json.loads(safe_path(output, f'frames/{index:05d}/result.json').read_text(encoding="utf-8"))
        same(row, exact, "frame record")
        if row["failed"]:
            failures += 1
            prior_geometry, prior_pixels = {}, {}
            continue
        if row["phase"] == "warmup":
            if row["methods"] or row["artifacts"]:
                raise ValueError("Warmup was included in live scoring")
            prior_geometry, prior_pixels = {}, {}
            continue
        successful += 1
        if row["frames_after_cut"] == 0:
            prior_geometry, prior_pixels = {}, {}
        if set(row["execution_order"]) != set(methods):
            raise ValueError("Missing independent method execution")
        geometry_sample = SimpleNamespace(metadata=row["metadata"])
        next_geometry = {}
        for method in methods:
            value = row["methods"][method]
            if not row["has_pixel_truth"] and value["metrics"]["ground_truth"] is not None:
                raise ValueError("Photographic data has invented GT accuracy")
            for region in value["regions"]:
                key = method, region["region_id"]
                same(region["geometry_truth"], geometry_score(region["geometry"], region["region_id"], geometry_sample), "geometry truth")
                same(region["temporal_geometry"], geometry_changes(prior_geometry.get(key), region["geometry"], row["motion_h"]), "aligned geometry")
                next_geometry[key] = region["geometry"]
                geometry_count += 1
                if method != "protection_v1" and region["bbox"] is not None:
                    if region["projected_width_max_abs_difference_px"] != 0 or region["projected_widths_px"] != region["output_widths_px"]:
                        raise ValueError("Frozen projected width changed")
                    widths += 1
        prior_geometry = next_geometry
        if not row["artifacts"].get("arrays"):
            prior_pixels = {}
            continue
        cached += 1
        image_path = safe_path(output, row["artifacts"]["input"])
        data_path = safe_path(output, row["artifacts"]["arrays"])
        if sha256(image_path) != row["input_png_sha256"] or sha256(data_path) != row["npz_sha256"]:
            raise ValueError("Checkpoint file hash differs")
        image = read_image(image_path)
        if hashlib.sha256(image.tobytes()).hexdigest() != row["decoded_bgr_sha256"]:
            raise ValueError("Checkpoint input pixels differ")
        with np.load(data_path, allow_pickle=False) as data:
            sample = SimpleNamespace(valid_mask=data["valid_mask"], **{k: data["gt__" + k] if "gt__" + k in data else None for k in GT_FIELDS})
            if (sample.paint_gt is not None) != row["has_pixel_truth"]:
                raise ValueError("Checkpoint GT label presence differs")
            next_pixels = {}
            for method in methods:
                alpha = data["alpha__" + method]
                composite, effective = composite_ad(image, data["ad_bgr"], data["ad_alpha"], alpha, data["foreground_alpha"])
                value = row["methods"][method]
                if hashlib.sha256(composite.tobytes()).hexdigest() != value["composite_sha256"] or hashlib.sha256(effective.tobytes()).hexdigest() != value["effective_alpha_sha256"]:
                    raise ValueError("Exact composite/effective alpha pixel SHA differs")
                same(value["metrics"], protection_metrics(alpha, effective, data["ad_alpha"], image, composite, sample), "checkpoint pixel metrics")
                current = dict(alpha=alpha, composite=composite, original=image, ad_alpha=data["ad_alpha"], valid=data["valid_mask"])
                if method in prior_pixels:
                    same(value["temporal"], aligned_output_metrics(prior_pixels[method], current, row["motion_h"]), "checkpoint aligned pixels")
                    temporal_pairs += 1
                next_pixels[method] = current
            prior_pixels = next_pixels
    same(report["summary"], summary(report["frames"], methods), "all numeric aggregates and capture events")
    primary = report.get("primary_method", methods[-1])
    if primary not in methods:
        raise ValueError("Primary candidate is not an evaluated method")
    for scene in {r["scene_id"] for r in report["frames"]}:
        scored = []
        for row in report["frames"]:
            if row["scene_id"] == scene and row["phase"] == "live" and not row["failed"]:
                truth = row["methods"][primary]["metrics"]["ground_truth"]
                if truth is not None and truth["paint_intrusion_ratio"] is not None:
                    scored.append(row)
        if scored:
            worst = max(scored, key=lambda r: r["methods"][primary]["metrics"]["ground_truth"]["paint_intrusion_ratio"])
            if "arrays" not in worst["artifacts"]:
                raise ValueError("Primary candidate worst GT intrusion was not cached")
    links = 0
    for path in output.rglob("*.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        for link in parser.paths:
            parsed = urlparse(link)
            if not parsed.scheme and not link.startswith("#"):
                safe_path(output, (path.parent / unquote(parsed.path)).resolve().relative_to(output))
                links += 1
        if path.parent.name == "review" and any(link.endswith((".npz", "input.png")) for link in parser.paths):
            raise ValueError("Curated review links full pixel cache")
    video_count = None
    if (output / "comparison.mp4").exists():
        cap = cv2.VideoCapture(str(output / "comparison.mp4"))
        video_count = 0
        while cap.read()[0]:
            video_count += 1
        cap.release()
        if video_count != successful:
            raise ValueError("Video live-frame count differs")
    result = dict(status="passed", report_sha256=sha256(report_path), audit_script_sha256=sha256(__file__),
        execution_source_root=str(verified_root), source_files_verified=len(report["source_sha256"]),
        frozen_files_verified=frozen_counts, frames=len(report["frames"]), successful_live_frames=successful,
        failed_frames=failures, cached_pixel_frames_verified=cached, uncached_pixels_not_recomputed=successful-cached,
        fixed_width_invariants_verified=widths, geometry_records_verified=geometry_count,
        cached_consecutive_method_pairs_verified=temporal_pairs, primary_worst_checkpoint_verified=primary,
        html_dependencies_verified=links,
        video_live_frames_decoded=video_count, scope="All numeric records/geometry/capture/aggregates; exact reconstructed pixels/GT only cached checkpoints; no segmentation rerun.")
    (output / "artifact_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args(argv)
    directories = [args.output] if (args.output / "report.json").exists() else sorted(p.parent for p in args.output.glob("*/report.json"))
    if not directories:
        parser.error("No refined reports")
    for directory in directories:
        print(json.dumps({"output": str(directory), **audit(directory, source_root=args.source_root)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
