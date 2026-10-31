"""Motion-align saved target masks; describe output changes without pixel GT."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


METHODS = {"calibrated": "visible_mask", "weak_v3_auto": "weak_v3_auto_mask"}


def _read(path):
    mask = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.ndim != 2:
        raise ValueError(f"Cannot decode mask: {path}")
    return mask


def _projection(frame):
    matrix = np.asarray(frame["world_to_image"], np.float64)
    if frame.get("resize_applied"):
        sx, sy = np.asarray(frame["processed_image_size"]) / np.asarray(frame["image_size"])
        matrix = np.array([[sx, 0., (sx - 1.) / 2.], [0., sy, (sy - 1.) / 2.], [0., 0., 1.]]) @ matrix
    return matrix


def _summary(rows):
    scored = [row for row in rows if row["aligned_xor_over_union"] is not None]
    values = [row["aligned_xor_over_union"] for row in scored]
    union = sum(row["union_pixels"] for row in scored)
    return {"candidate_pairs": len(rows), "scored_pairs": len(scored),
            "missing_output_pairs": sum(row["missing_output"] for row in rows),
            "no_common_domain_pairs": sum(row["common_domain_pixels"] == 0 for row in rows),
            "mean_aligned_xor_over_union": float(np.mean(values)) if values else None,
            "weighted_aligned_xor_over_union": sum(row["xor_pixels"] for row in scored) / union if union else None,
            "p95_aligned_xor_over_union": float(np.percentile(values, 95)) if values else None}


def diagnose(output):
    output = Path(output).resolve()
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows, skipped_scene_boundaries, unavailable_target_pairs = [], 0, 0
    for previous, current in zip(report["frames"], report["frames"][1:]):
        if previous["scene_id"] != current["scene_id"] or current.get("force_cut", False):
            skipped_scene_boundaries += 1
            continue
        motion = _projection(current) @ np.linalg.inv(_projection(previous))
        previous_regions = {region["region_id"]: region for region in previous["regions"]}
        for region in current["regions"]:
            prior = previous_regions[region["region_id"]]
            if prior["bbox"] is None or region["bbox"] is None:
                unavailable_target_pairs += 1
                continue
            px, py, _, _ = prior["bbox"]
            x0, y0, x1, y1 = region["bbox"]
            local = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]]) @ motion @ np.array(
                [[1., 0., px], [0., 1., py], [0., 0., 1.]])
            size = (x1 - x0, y1 - y0)
            previous_extent = _read(output / prior["artifacts"]["target_extent"])
            current_extent = _read(output / region["artifacts"]["target_extent"])
            warped_extent = cv2.warpPerspective(previous_extent, local, size, flags=cv2.INTER_NEAREST)
            domain = (warped_extent != 0) & (current_extent != 0)
            for method, artifact in METHODS.items():
                if artifact not in prior["artifacts"] or artifact not in region["artifacts"]:
                    continue
                previous_mask = _read(output / prior["artifacts"][artifact])
                current_mask = _read(output / region["artifacts"][artifact])
                warped = cv2.warpPerspective(previous_mask, local, size, flags=cv2.INTER_NEAREST)
                before, after = (warped != 0) & domain, (current_mask != 0) & domain
                common = int(np.count_nonzero(domain))
                before_pixels, after_pixels = int(np.count_nonzero(before)), int(np.count_nonzero(after))
                missing = bool(common and (before_pixels == 0 or after_pixels == 0))
                union, difference = int(np.count_nonzero(before | after)), int(np.count_nonzero(before ^ after))
                rows.append({"method": method, "scene_id": current["scene_id"], "region_id": region["region_id"],
                             "previous_frame_id": previous["frame_id"], "frame_id": current["frame_id"],
                             "replay_delta_ms": current["timestamp_ms"] - previous["timestamp_ms"],
                             "common_domain_pixels": common, "warped_previous_pixels": before_pixels,
                             "current_pixels": after_pixels, "missing_output": missing,
                             "union_pixels": union, "xor_pixels": difference,
                             "aligned_xor_over_union": difference / union if common and union and not missing else None})
    grouped = defaultdict(list)
    by_pair = defaultdict(dict)
    for row in rows:
        grouped[(row["scene_id"], row["region_id"], row["method"])].append(row)
        by_pair[(row["scene_id"], row["region_id"], row["previous_frame_id"], row["frame_id"])][row["method"]] = row
    matched = [pair for pair in by_pair.values() if all(method in pair and pair[method]["aligned_xor_over_union"] is not None
                                                       for method in METHODS)]
    result = {"schema_version": 1, "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
              "source_sha256": report["source_sha256"],
              "notes": ["Output-change diagnostics only: no annotated visible-white-line pixel truth is available.",
                        "Ground-plane homographies supplied by the dataset align previous ROI pixels into the current ROI.",
                        "Both methods are restricted to the same intersection of previous/current finite target extents; out-of-target v3 extensions are excluded here.",
                        "Masks and target domains use nearest-neighbor motion warping; aliasing can affect this diagnostic.",
                        "Occlusion, appearing/disappearing paint, calibration label noise and false-positive masks may change these values; lower does not establish better accuracy or visual quality.",
                        "Missing previous/current output in a nonempty common domain is counted explicitly and left unscored, never rewarded as zero jitter.",
                        "The frozen v3 comparison cold-starts each ROI with no geometric prior or temporal history; this is not a controlled temporal-only ablation.",
                        "Replay timestamps may assume a rate when source fps is unavailable; see the original report metadata."],
              "skipped_scene_boundaries": skipped_scene_boundaries,
              "unavailable_target_pairs": unavailable_target_pairs,
              "methods": {method: _summary([row for row in rows if row["method"] == method]) for method in METHODS},
              "common_scored_pairs": {"count": len(matched),
                                      "methods": {method: _summary([pair[method] for pair in matched]) for method in METHODS}},
              "scenes": [{"scene_id": key[0], "region_id": key[1], "method": key[2], **_summary(values)}
                         for key, values in sorted(grouped.items())], "pairs": rows}
    (output / "temporal_diagnostics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8", newline="\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for output in args.outputs:
        result = diagnose(output)
        print(json.dumps({"output": str(output), "methods": result["methods"], "scenes": result["scenes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
