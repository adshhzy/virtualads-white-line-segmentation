"""Same-prior protection evaluation with actual advertisement composites.

White-paint truth is available only from the independent synthetic generator.
On photographs and real video, mask changes and blocked ad area are diagnostics,
not accuracy. All three strategies use the same projected targets, image,
motion, advertisement and supplied foreground mask in each frame.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import platform
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

from experiments.evaluation.evaluate_calibrated import _jsonable, _label, _panel, _read_image, _write_image, _write_json
from white_line.observations import LineGeometry
from white_line.protection_compositing import composite_ad


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS = ("visible_baseline", "raw_projection", "stable_protection")
METHOD_LABELS = {"visible_baseline": "Visible mask baseline",
                 "raw_projection": "Raw projected band",
                 "stable_protection": "Stable protection alpha"}
GT_FIELDS = ("paint_gt", "paint_under_foreground_gt", "foreground_gt", "trench_gt",
             "missing_paint_gt", "pale_soil_gt", "physical_paint_gt")


@dataclass
class ReplaySample:
    image: np.ndarray
    scene_id: str
    frame_id: int
    timestamp_ms: float
    priors: dict = field(default_factory=dict)
    motion_h: np.ndarray | None = None
    force_cut: bool = False
    occlusion_mask: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    world_to_image: np.ndarray | None = None
    segments_world: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_hashes():
    files = list((PROJECT_ROOT / "white_line").rglob("*.py"))
    files += list((PROJECT_ROOT / "core").rglob("*.py")) + list((PROJECT_ROOT / "core").rglob("*.c"))
    files += list((PROJECT_ROOT / "experiments").rglob("*.py"))
    files += list((PROJECT_ROOT / "examples").rglob("*.py"))
    files += list((PROJECT_ROOT / "white_line" / "baselines").rglob("*.json"))
    files += list((PROJECT_ROOT / "configs").rglob("*.json"))
    files += [PROJECT_ROOT / "scripts/evaluation/run_protection_compare.py"]
    for relative in ("scripts/data/prepare_protection_samples.py",):
        if (PROJECT_ROOT / relative).is_file():
            files.append(PROJECT_ROOT / relative)
    return {path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in sorted(set(files))}


def normalized_mask(value, shape, *, default=0.):
    if value is None:
        return np.full(shape, default, np.float32)
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "buif" or not np.isfinite(array).all():
        raise ValueError("Mask must be finite and match the current full frame")
    if array.dtype == np.uint8 and array.max(initial=0) > 1:
        array = array.astype(np.float32) / 255.
    if np.any(array < 0) or np.any(array > 1):
        raise ValueError("Normalized alpha must be in [0,1]")
    return array.astype(np.float32, copy=True)


def _geometry_dict(geometry):
    return geometry.to_dict() if geometry is not None else None


def _geometry(value):
    return None if value is None else LineGeometry(value["p0"], value["p1"], value["width0"], value["width1"])


def _statistics(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {"count": len(values), "mean": float(np.mean(values)), "p50": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 1e-8 else None


def protection_metrics(alpha, effective_ad_alpha, ad_alpha, original, composite, sample):
    """Separate physically labelled costs from descriptive blocked-ad proxies."""
    shape = alpha.shape
    valid = normalized_mask(getattr(sample, "valid_mask", None), shape, default=1.)
    advertised = ad_alpha * valid
    result = {"proxy": {"protection_mass": float(np.sum(alpha * valid, dtype=np.float64)),
                         "protected_pixels_at_half": int(np.count_nonzero((alpha >= .5) & (valid > .5))),
                         "ad_mass": float(np.sum(advertised, dtype=np.float64)),
                         "blocked_ad_mass": float(np.sum((ad_alpha - effective_ad_alpha) * valid, dtype=np.float64))},
              "ground_truth": None}
    result["proxy"]["blocked_ad_fraction"] = _ratio(result["proxy"]["blocked_ad_mass"], result["proxy"]["ad_mass"])
    if getattr(sample, "paint_gt", None) is None:
        return result
    paint = normalized_mask(sample.paint_gt, shape)
    foreground = normalized_mask(getattr(sample, "foreground_gt", None), shape)
    gt = {}
    paint_domain = paint * valid
    gt["paint_ad_mass"] = float(np.sum(ad_alpha * paint_domain, dtype=np.float64))
    gt["paint_intrusion_mass"] = float(np.sum(effective_ad_alpha * paint_domain, dtype=np.float64))
    gt["paint_intrusion_ratio"] = _ratio(gt["paint_intrusion_mass"], gt["paint_ad_mass"])
    color_error = np.mean(np.abs(composite.astype(np.float32) - original.astype(np.float32)), axis=2) / 255.
    gt["paint_color_error_mass"] = float(np.sum(color_error * paint_domain, dtype=np.float64))
    gt["visible_paint_mass"] = float(np.sum(paint_domain, dtype=np.float64))
    gt["paint_composite_color_mae"] = _ratio(gt["paint_color_error_mass"], gt["visible_paint_mass"])
    footprint = normalized_mask(getattr(sample, "trench_gt", None), shape)
    outside = (footprint == 0) if getattr(sample, "trench_gt", None) is not None else np.zeros(shape, bool)
    domains = {
        "unpainted_target": footprint * (paint < .05) * (foreground < .05),
        "missing_paint": normalized_mask(getattr(sample, "missing_paint_gt", None), shape) * (foreground < .05),
        "pale_soil": normalized_mask(getattr(sample, "pale_soil_gt", None), shape) * (foreground < .05),
        "outside_expected_footprint": outside * (foreground < .05),
        "total_nonpaint": (paint < .05) * (foreground < .05),
    }
    blocked_weight = np.divide(ad_alpha - effective_ad_alpha, ad_alpha,
                               out=np.zeros(shape, np.float32), where=ad_alpha > 1e-5)
    for name, domain in domains.items():
        weights = domain * valid
        gt[name + "_ad_mass"] = float(np.sum(ad_alpha * weights, dtype=np.float64))
        gt[name + "_blocked_mass"] = float(np.sum((ad_alpha - effective_ad_alpha) * weights, dtype=np.float64))
        gt[name + "_blocked_ratio"] = _ratio(gt[name + "_blocked_mass"], gt[name + "_ad_mass"])
        gt[name + "_equivalent_blocked_pixels"] = float(np.sum(blocked_weight * weights, dtype=np.float64))
    gt["foreground_ad_mass"] = float(np.sum(ad_alpha * foreground * valid, dtype=np.float64))
    gt["foreground_intrusion_mass"] = float(np.sum(effective_ad_alpha * foreground * valid, dtype=np.float64))
    gt["foreground_intrusion_ratio"] = _ratio(gt["foreground_intrusion_mass"], gt["foreground_ad_mass"])
    result["ground_truth"] = gt
    return result


def aligned_output_metrics(previous, current, motion_h):
    """Compare saved alpha/composites in co-visible ad support after motion.

    Current and previous source-video changes are reported as context. Missing
    line protection is counted separately, never scored as zero instability.
    """
    empty = {"available": False, "reason": "no_previous_or_motion", "missing_output": False,
             "alpha_l1_over_union_mass": None, "alpha_mae_in_union": None,
             "composite_mae_in_ad_overlap": None, "source_mae_in_ad_overlap": None,
             "ad_residual_mae_in_ad_overlap": None, "union_pixels": 0, "ad_overlap_pixels": 0}
    if previous is None or motion_h is None:
        return empty
    h, w = current["alpha"].shape
    matrix = np.asarray(motion_h, np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return {**empty, "reason": "invalid_motion"}
    def warp(array, nearest=False):
        return cv2.warpPerspective(array, matrix, (w, h), flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
    prior_alpha = warp(previous["alpha"])
    prior_valid = warp(previous["valid"], nearest=True) > .5
    overlap = ((current["valid"] > .5) & prior_valid & (current["ad_alpha"] > .05)
               & (warp(previous["ad_alpha"]) > .05))
    count = int(np.count_nonzero(overlap))
    if not count:
        return {**empty, "reason": "no_common_ad_domain"}
    before = prior_alpha * overlap
    after = current["alpha"] * overlap
    union = (before > 1e-5) | (after > 1e-5)
    missing = not np.any(before > 1e-5) or not np.any(after > 1e-5)
    union_mass = float(np.sum(np.maximum(before, after), dtype=np.float64))
    difference = np.abs(before - after)
    prior_composite = warp(previous["composite"].astype(np.float32))
    prior_original = warp(previous["original"].astype(np.float32))
    composite = current["composite"].astype(np.float32)
    original = current["original"].astype(np.float32)
    def mean_color(array):
        return float(np.mean(np.abs(array)[overlap], dtype=np.float64) / 255.)
    return {"available": True, "reason": "ok", "missing_output": bool(missing),
            "alpha_l1_over_union_mass": _ratio(float(np.sum(difference, dtype=np.float64)), union_mass) if not missing else None,
            "alpha_mae_in_union": float(np.mean(difference[union])) if np.any(union) and not missing else None,
            "composite_mae_in_ad_overlap": mean_color(composite - prior_composite),
            "source_mae_in_ad_overlap": mean_color(original - prior_original),
            "ad_residual_mae_in_ad_overlap": mean_color((composite - original) - (prior_composite - prior_original)),
            "union_pixels": int(np.count_nonzero(union)), "ad_overlap_pixels": count}


def aligned_geometry_metrics(previous, current, motion_h):
    output = {"available": False, "normal_endpoint_mae_px": None, "width_endpoint_mae_px": None}
    if previous is None or current is None or motion_h is None:
        return output
    try:
        before = _geometry(previous).transformed(motion_h)
        after = _geometry(current).aligned_to(before)
    except (ValueError, np.linalg.LinAlgError):
        return output
    residual = np.stack((after.p0 - before.p0, after.p1 - before.p1)) @ before.normal
    return {"available": True, "normal_endpoint_mae_px": float(np.mean(np.abs(residual))),
            "width_endpoint_mae_px": float(np.mean(np.abs(np.array([after.width0, after.width1]) - [before.width0, before.width1])))}


class SceneAdvertisement:
    """Reference ad patches advected by independent scene motion, never alpha."""
    def __init__(self):
        self.scene = None
        self.reference = self.coverage = None
        self.cumulative = np.eye(3)

    def render(self, sample, regions):
        image = sample.image
        h, w = image.shape[:2]
        reset = self.scene != sample.scene_id or sample.force_cut or self.reference is None or self.reference.shape != image.shape
        if reset:
            yy, xx = np.indices((h, w))
            checks = ((xx // max(12, w // 12) + yy // max(12, h // 8)) % 2) != 0
            self.reference = np.zeros_like(image)
            self.reference[checks], self.reference[~checks] = (185, 40, 180), (30, 170, 240)
            for y in range(max(18, h // 7), h, max(35, h // 4)):
                cv2.putText(self.reference, "VIRTUAL ADS", (max(4, w // 20), y), cv2.FONT_HERSHEY_SIMPLEX,
                            max(.35, min(2., w / 800.)), (245, 245, 245), max(1, w // 800), cv2.LINE_AA)
            self.coverage = np.zeros((h, w), np.float32)
            for region in regions:
                if region.bbox is None:
                    continue
                ends = np.asarray(region.projected_endpoints, np.float64)
                if ends.shape != (2, 2) or not np.isfinite(ends).all() or np.max(np.abs(ends)) > 1e6:
                    continue
                vector = ends[1] - ends[0]
                length = float(np.linalg.norm(vector))
                if length < 1e-6:
                    continue
                direction, normal = vector / length, np.array([-vector[1], vector[0]]) / length
                geometry = getattr(region, "raw_protection_geometry", None) or region.geometry
                width = max(1., geometry.width if geometry is not None else 4.)
                radius, margin = max(24., 8 * width), max(12., 2 * width)
                start, stop = ends[0] - margin * direction, ends[1] + margin * direction
                polygon = np.rint([start + radius * normal, stop + radius * normal,
                                    stop - radius * normal, start - radius * normal]).astype(np.int32)
                cv2.fillConvexPoly(self.coverage, polygon, .85)
            self.cumulative = np.eye(3)
            self.scene = sample.scene_id
        elif sample.motion_h is not None:
            self.cumulative = np.asarray(sample.motion_h, np.float64) @ self.cumulative
        color = cv2.warpPerspective(self.reference, self.cumulative, (w, h), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpPerspective(self.coverage, self.cumulative, (w, h), flags=cv2.INTER_LINEAR)
        alpha *= normalized_mask(getattr(sample, "valid_mask", None), (h, w), default=1.)
        return color, alpha


def _compose_methods(result, shape):
    alphas = {method: np.zeros(shape, np.float32) for method in METHODS}
    regions = []
    for region in result.regions:
        record = {"region_id": region.region_id, "bbox": region.bbox, "status": region.status,
                  "diagnostics": region.diagnostics, "timings_ms": region.timings_ms,
                  "geometries": {"visible_baseline": _geometry_dict(region.geometry),
                                 "raw_projection": _geometry_dict(getattr(region, "raw_protection_geometry", None)),
                                 "stable_protection": _geometry_dict(region.protection_geometry)},
                  "missing": {method: False for method in METHODS}}
        if region.bbox is not None:
            x0, y0, x1, y1 = map(int, region.bbox)
            if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
                raise ValueError("Pipeline bbox must be clipped full-frame xyxy")
            patches = {"visible_baseline": np.asarray(region.visible_mask, np.float32) / 255.,
                       "raw_projection": region.raw_protection_alpha, "stable_protection": region.protection_alpha}
            for method, patch in patches.items():
                value = np.asarray(patch)
                if value.shape != (y1 - y0, x1 - x0) or not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1):
                    raise ValueError(f"Invalid ROI alpha for {method}")
                np.maximum(alphas[method][y0:y1, x0:x1], value, out=alphas[method][y0:y1, x0:x1])
                record["missing"][method] = not np.any(value > 1e-5)
        regions.append(record)
    return alphas, regions


def _frame_sheet(image, ad, composites, alphas, panel_shape=(320, 200)):
    panels = [("Original current frame", image)]
    panels += [(METHOD_LABELS[method], composites[method]) for method in METHODS]
    panels += [("Shared ad layer", ad)]
    panels += [(METHOD_LABELS[method] + " alpha", cv2.applyColorMap(np.rint(alphas[method] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)) for method in METHODS]
    tiles = [_label(_panel(array, *panel_shape), name) for name, array in panels]
    return np.vstack((np.hstack(tiles[:4]), np.hstack(tiles[4:])))


def _summary(records):
    successful = [row for row in records if not row.get("failed")]
    methods = {}
    for method in METHODS:
        method_rows = [row["methods"][method] for row in successful]
        truth_rows = [row["metrics"]["ground_truth"] for row in method_rows if row["metrics"]["ground_truth"] is not None]
        totals = {}
        if truth_rows:
            for key in truth_rows[0]:
                if key.endswith(("_mass", "_pixels")):
                    totals[key] = float(sum(row[key] for row in truth_rows))
            for name in ("paint", "foreground"):
                totals[name + "_intrusion_ratio"] = _ratio(totals[name + "_intrusion_mass"], totals[name + "_ad_mass"])
            for name in ("unpainted_target", "missing_paint", "pale_soil", "outside_expected_footprint", "total_nonpaint"):
                totals[name + "_blocked_ratio"] = _ratio(totals[name + "_blocked_mass"], totals[name + "_ad_mass"])
            totals["paint_composite_color_mae"] = _ratio(totals["paint_color_error_mass"], totals["visible_paint_mass"])
        temporal = [row["temporal"] for row in method_rows]
        methods[method] = {
            "frames": len(method_rows), "ground_truth_frames": len(truth_rows),
            "frames_with_missing_target": sum(row["missing_targets"] > 0 for row in method_rows),
            "missing_target_count": sum(row["missing_targets"] for row in method_rows),
            "ground_truth": totals if truth_rows else None,
            "proxy_blocked_ad_fraction": _statistics([row["metrics"]["proxy"]["blocked_ad_fraction"] for row in method_rows]),
            "temporal_available_pairs": sum(row["available"] for row in temporal),
            "temporal_missing_output_pairs": sum(row["missing_output"] for row in temporal),
            "alpha_l1_over_union_mass": _statistics([row["alpha_l1_over_union_mass"] for row in temporal]),
            "composite_mae_in_ad_overlap": _statistics([row["composite_mae_in_ad_overlap"] for row in temporal]),
            "ad_residual_mae_in_ad_overlap": _statistics([row["ad_residual_mae_in_ad_overlap"] for row in temporal]),
            "composite_ms": _statistics([row["composite_ms"] for row in method_rows]),
            "geometry_normal_endpoint_mae_px": _statistics([item["normal_endpoint_mae_px"] for row in method_rows for item in row["geometry_temporal"]]),
            "geometry_width_endpoint_mae_px": _statistics([item["width_endpoint_mae_px"] for row in method_rows for item in row["geometry_temporal"]]),
        }
    timing_keys = sorted({key for row in successful for key in row["pipeline_timings_ms"]})
    return {"frames": len(records), "successful_frames": len(successful),
            "failed_frames": sum(bool(row.get("failed")) for row in records),
            "pipeline_wall_ms": _statistics([row["pipeline_wall_ms"] for row in successful]),
            "composition_of_alpha_ms": _statistics([row["compose_alpha_ms"] for row in successful]),
            "pipeline_stages_ms": {key: _statistics([row["pipeline_timings_ms"].get(key) for row in successful]) for key in timing_keys},
            "methods": methods}


def motion_provenance(records):
    """Distinguish known generated warps from same-calibration real-video H."""
    if records and all(row.get("input_mode") == "world_to_image" for row in records):
        return {"source": "adjacent_transforms_from_same_supplied_calibration_H",
                "independent_of_projection_prior": False,
                "description": "H_current @ inv(H_previous) comes from the same published calibration used to generate raw projected bands; it is not independent motion ground truth.",
                "interpretation": "Raw geometry aligns by construction. Lower raw-band change under this reference cannot establish better visual stability than another strategy."}
    kinds = {row.get("metadata", {}).get("kind") for row in records}
    if kinds and kinds <= {"original_roi"}:
        return {"source": "no_temporal_alignment_independent_static_photographs",
                "independent_of_projection_prior": None,
                "description": "Each source photograph resets state; no temporal stability score is produced."}
    if kinds and kinds <= {"derived_photo", "synthetic"}:
        return {"source": "known_generated_image_transform",
                "independent_of_projection_prior": True,
                "description": "The scene generator supplies the image transform independently of injected target-prior position/width perturbations; photographs still have no paint-pixel truth."}
    return {"source": "caller_supplied_motion_reference", "independent_of_projection_prior": None,
            "description": "Independence and accuracy of caller-supplied motion are not established by this runner."}


def run_dataset(name, samples, output, *, pipeline_factory=None, fps=30., make_video=True):
    """Run one ordered dataset; failures remain explicit and produce exit status."""
    if pipeline_factory is None:
        from white_line.protection import ProtectedWhiteLineSegmenter
        pipeline_factory = ProtectedWhiteLineSegmenter
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    pipeline = pipeline_factory()
    ad_scene = SceneAdvertisement()
    records, previous_outputs, previous_geometries = [], {}, {}
    previous_scene = None
    video_writer = None
    gpu_fixture_written = False
    reset_after_error = False
    source_hashes = _source_hashes()
    try:
        for index, sample in enumerate(samples):
            folder = output / "frames" / f"{index:05d}"
            image = sample.image
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Replay images must be uint8 BGR")
            _write_image(folder / "input.png", image)
            record = {"index": index, "scene_id": sample.scene_id, "frame_id": sample.frame_id,
                      "timestamp_ms": sample.timestamp_ms, "image_size": [image.shape[1], image.shape[0]],
                      "decoded_bgr_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                      "metadata": sample.metadata, "priors": getattr(sample, "priors", {}),
                      "motion_h": sample.motion_h, "force_cut": sample.force_cut,
                      "input_mode": sample.metadata.get("input_mode", "projected_priors"),
                      "has_pixel_truth": getattr(sample, "paint_gt", None) is not None,
                      "artifacts": {"input": f"frames/{index:05d}/input.png"}, "failed": False}
            cut = sample.force_cut or previous_scene != sample.scene_id or reset_after_error
            if cut:
                previous_outputs, previous_geometries = {}, {}
            try:
                started = perf_counter()
                common = dict(scene_id=sample.scene_id, force_cut=bool(sample.force_cut or reset_after_error),
                              occlusion_mask=sample.occlusion_mask,
                              calibration_confidence=sample.metadata.get("calibration_confidence", 1.))
                if record["input_mode"] == "projected_priors":
                    result = pipeline.process_projected(image, sample.frame_id, sample.timestamp_ms,
                                                        priors=sample.priors, motion_h=sample.motion_h, **common)
                else:
                    result = pipeline.process(image, sample.frame_id, sample.timestamp_ms,
                                              world_to_image=sample.world_to_image,
                                              segments_world=sample.segments_world, **common)
                pipeline_ms = (perf_counter() - started) * 1000
                started = perf_counter()
                alphas, region_records = _compose_methods(result, image.shape[:2])
                compose_ms = (perf_counter() - started) * 1000
                ad_image, ad_alpha = ad_scene.render(sample, result.regions)
                foreground = normalized_mask(sample.occlusion_mask, image.shape[:2])
                valid = normalized_mask(sample.valid_mask, image.shape[:2], default=1.)
                arrays = {"ad_bgr": ad_image, "ad_alpha": ad_alpha, "foreground_alpha": foreground,
                          "valid_mask": valid, "motion_h": np.eye(3) if sample.motion_h is None else np.asarray(sample.motion_h)}
                for field_name in GT_FIELDS:
                    value = getattr(sample, field_name, None)
                    if value is not None:
                        arrays["gt__" + field_name] = np.asarray(value)
                composites, methods = {}, {}
                next_geometries = {}
                for method in METHODS:
                    started = perf_counter()
                    composite, effective_alpha = composite_ad(image, ad_image, ad_alpha, alphas[method], foreground)
                    composite_ms = (perf_counter() - started) * 1000
                    composites[method] = composite
                    current = {"alpha": alphas[method], "ad_alpha": ad_alpha, "valid": valid,
                               "composite": composite, "original": image}
                    temporal = aligned_output_metrics(previous_outputs.get(method), current, None if cut else sample.motion_h)
                    geometric = []
                    for region in region_records:
                        key = (region["region_id"], method)
                        geometry = region["geometries"][method]
                        geometric.append({"region_id": region["region_id"], **aligned_geometry_metrics(
                            previous_geometries.get(key), geometry, None if cut else sample.motion_h)})
                        next_geometries[key] = geometry
                    methods[method] = {"composite_ms": composite_ms,
                                       "missing_targets": sum(region["missing"][method] for region in region_records),
                                       "metrics": protection_metrics(alphas[method], effective_alpha, ad_alpha, image, composite, sample),
                                       "temporal": temporal, "geometry_temporal": geometric}
                    arrays["alpha__" + method] = alphas[method]
                    arrays["composite__" + method] = composite
                    arrays["effective__" + method] = effective_alpha
                    previous_outputs[method] = current
                    alpha_path = folder / (method + "_alpha.png")
                    _write_image(alpha_path, np.rint(alphas[method] * 65535).astype(np.uint16))
                    record["artifacts"][method + "_alpha"] = alpha_path.relative_to(output).as_posix()
                previous_geometries = next_geometries
                np.savez_compressed(folder / "arrays.npz", **arrays)
                if not gpu_fixture_written:
                    np.savez_compressed(output / "gpu_input.npz", frame_bgr=image,
                                        protection_alpha=alphas["stable_protection"],
                                        raw_protection_alpha=alphas["raw_projection"],
                                        visible_baseline_alpha=alphas["visible_baseline"],
                                        foreground_alpha=foreground, ad_bgr=ad_image, ad_alpha=ad_alpha)
                    gpu_fixture_written = True
                sheet = _frame_sheet(image, ad_image, composites, alphas)
                _write_image(folder / "comparison.jpg", sheet)
                record["artifacts"].update({"arrays": f"frames/{index:05d}/arrays.npz",
                                            "comparison": f"frames/{index:05d}/comparison.jpg"})
                for region_index, region in enumerate(region_records):
                    if region["bbox"] is None:
                        continue
                    x0, y0, x1, y1 = region["bbox"]
                    crop = image[y0:y1, x0:x1]
                    crop_composites = {method: composites[method][y0:y1, x0:x1] for method in METHODS}
                    crop_alphas = {method: alphas[method][y0:y1, x0:x1] for method in METHODS}
                    crop_folder = folder / f"region_{region_index}"
                    crop_shape = (max(240, min(420, 2 * crop.shape[1])), max(240, min(420, 2 * crop.shape[0])))
                    _write_image(crop_folder / "comparison.jpg", _frame_sheet(crop, ad_image[y0:y1, x0:x1], crop_composites, crop_alphas, crop_shape))
                    record["artifacts"][f"region_{region_index}_comparison"] = (crop_folder / "comparison.jpg").relative_to(output).as_posix()
                    _write_image(crop_folder / "input.png", crop)
                    record["artifacts"][f"region_{region_index}_input"] = (crop_folder / "input.png").relative_to(output).as_posix()
                    for method in METHODS:
                        _write_image(crop_folder / (method + "_composite.png"), crop_composites[method])
                        record["artifacts"][f"region_{region_index}_{method}"] = (crop_folder / (method + "_composite.png")).relative_to(output).as_posix()
                record.update({"regions": region_records, "methods": methods,
                               "active_targets": sum(region["bbox"] is not None for region in region_records),
                               "pipeline_wall_ms": pipeline_ms, "compose_alpha_ms": compose_ms,
                               "pipeline_timings_ms": result.timings_ms, "pipeline_diagnostics": result.diagnostics})
                if make_video:
                    if video_writer is None:
                        video_writer = cv2.VideoWriter(str(output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
                        if not video_writer.isOpened():
                            raise RuntimeError("Cannot open comparison video")
                    video_writer.write(_panel(sheet, 1280, 720))
                reset_after_error = False
            except Exception as error:
                record.update({"failed": True, "error_type": type(error).__name__, "error": str(error)})
                previous_outputs, previous_geometries = {}, {}
                reset_after_error = True
                ad_scene.scene = None
            previous_scene = sample.scene_id
            record = _jsonable(record)
            _write_json(folder / "result.json", record)
            records.append(record)
    finally:
        if video_writer is not None:
            video_writer.release()
    if source_hashes != _source_hashes():
        raise RuntimeError("Evaluation implementation changed during replay; rerun after freezing sources")
    if not records:
        raise ValueError("Dataset yielded no frames")
    report = {"schema_version": "protection-comparison-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": name, "methods": list(METHODS), "source_sha256": source_hashes,
              "opencv_version": cv2.__version__, "opencv_threads": cv2.getNumThreads(), "platform": platform.platform(),
              "fps_for_playback": fps, "summary": _summary(records), "frames": records,
              "motion_provenance": motion_provenance(records),
              "notes": [
                  "All strategies use exactly the same projected targets, original image, supplied motion, advertisement and foreground alpha.",
                  "visible_baseline is the frozen calibrated pixel algorithm at the supplied prior; direct-ROI samples are not the previous full-camera entry point.",
                  "Protection alpha retains original current-frame colour; it is not white-paint confidence and never repaints a line.",
                  "Only independent synthetic paint labels authorize ground-truth intrusion/nonpaint blockage metrics; photographic metrics are descriptive proxies.",
                  "A geometric band may protect truly missing paint and pale soil; those costs are measured separately, not labelled recovered paint.",
                  "outside_expected_footprint measures blocked ad outside the synthetic target-line footprint after excluding foreground; it is not a full-pitch grass semantic label. Absolute equivalent blocked pixels accompany ratios.",
                  "Temporal values use the supplied motion reference and common ad support; see motion_provenance for whether it is independent of projected priors. Source changes, occlusion, calibration errors and resampling contribute to composite changes.",
                  "Missing protection is counted and left unscored for alpha instability; an empty prediction is never rewarded as stable.",
                  "pipeline_wall_ms measures the shared visible path plus new protection. Stage times and each compositor are separate; three independent detector runs are not claimed.",
                  "Generation, image decoding, metric calculation, serialization, previews and video encoding are excluded from pipeline/compositor timing.",
                  "CPU reference composites exercise the production protection-compositing formula; separate renderer integration validates the actual GPU renderer.",
                  "Single-pass timing includes initialization and is not a live streaming latency guarantee."]}
    _write_json(output / "report.json", report)
    columns = ("index", "scene_id", "frame_id", "method", "failed", "pipeline_wall_ms", "composite_ms",
               "missing_targets", "paint_intrusion_ratio", "missing_paint_blocked_ratio", "pale_soil_blocked_ratio",
               "outside_expected_footprint_blocked_ratio", "outside_expected_footprint_equivalent_blocked_pixels",
               "total_nonpaint_equivalent_blocked_pixels",
               "proxy_blocked_ad_fraction", "alpha_l1_over_union_mass", "composite_mae_in_ad_overlap")
    with (output / "timings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            for method in METHODS:
                row = {key: record[key] for key in ("index", "scene_id", "frame_id", "failed")}
                row["method"] = method
                if not record["failed"]:
                    values = record["methods"][method]
                    truth = values["metrics"]["ground_truth"] or {}
                    row.update({"pipeline_wall_ms": record["pipeline_wall_ms"], "composite_ms": values["composite_ms"],
                                "missing_targets": values["missing_targets"],
                                "proxy_blocked_ad_fraction": values["metrics"]["proxy"]["blocked_ad_fraction"],
                                **{key: truth.get(key) for key in ("paint_intrusion_ratio", "missing_paint_blocked_ratio", "pale_soil_blocked_ratio",
                                    "outside_expected_footprint_blocked_ratio", "outside_expected_footprint_equivalent_blocked_pixels",
                                    "total_nonpaint_equivalent_blocked_pixels")},
                                **{key: values["temporal"].get(key) for key in ("alpha_l1_over_union_mass", "composite_mae_in_ad_overlap")}})
                writer.writerow(row)
    _render_html(output, report)
    _render_compact_review(output, report)
    return report


def _render_html(output, report):
    sections = []
    for row in report["frames"]:
        title = f'{row["index"]:03d} | {row["scene_id"]} | frame {row["frame_id"]}'
        content = f'<p>{html.escape(row.get("error", ""))}</p>' if row["failed"] else (
            f'<img loading="lazy" src="{html.escape(row["artifacts"]["comparison"], quote=True)}">'
            f'<p>{row["pipeline_wall_ms"]:.2f} ms shared pipeline · '
            + ("Synthetic pixel truth available" if row["has_pixel_truth"] else "No pixel truth; proxies only") + '</p>')
        if not row["failed"]:
            for key, path in row["artifacts"].items():
                if key.startswith("region_") and key.endswith("_comparison"):
                    content += f'<details><summary>{html.escape(key)} · target crop detail</summary><img loading="lazy" src="{html.escape(path, quote=True)}"></details>'
        links = " · ".join(f'<a href="{html.escape(path, quote=True)}">{html.escape(name)}</a>' for name, path in row["artifacts"].items())
        sections.append(f'<section><h2>{html.escape(title)}</h2>{content}<p>{links}</p></section>')
    video = '<video controls preload="metadata" src="comparison.mp4"></video>' if (output / "comparison.mp4").is_file() else ''
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Protection alpha comparison</title><style>body{{font:16px system-ui;max-width:1400px;margin:25px auto;padding:0 20px;background:#17191d;color:#eee}}a{{color:#80caff}}img,video{{max-width:100%;height:auto}}section{{border-top:1px solid #777;margin-top:30px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.note{{background:#343324;padding:16px}}</style>
<h1>同一投影先验下的白线保护与实际广告合成</h1><p>{html.escape(str(report["dataset"]))}</p>
<div class="note">左起：当前原图、可见像素 mask 保护、未稳定的投影条带、稳定 protection_alpha。下排为同一广告与保护权重。保护表示保留当前原像素，不表示检测到白漆。只有合成 GT 可计算白线侵入和无漆区域阻挡；七图及真实视频只报告变化与面积代理指标。</div>
<p><a href="report.json">Report with exact definitions and timings</a> · <a href="timings.csv">Per-frame timings and scores</a></p>
<details><summary>Summary</summary><pre>{html.escape(json.dumps(report["summary"], ensure_ascii=False, indent=2))}</pre></details>{video}{''.join(sections)}</html>'''
    (output / "index.html").write_text(body, encoding="utf-8", newline="\n")


def _render_compact_review(output, report):
    """Small publishable dependency closure: selected previews, no raw arrays."""
    grouped = defaultdict(list)
    for row in report["frames"]:
        grouped[row["scene_id"]].append(row)
    selected = defaultdict(list)
    for rows in grouped.values():
        for label, row in (("first", rows[0]), ("middle", rows[len(rows) // 2]), ("last", rows[-1])):
            selected[row["index"]].append(label)
        failures = [row for row in rows if row["failed"]]
        for row in failures:
            selected[row["index"]].append("pipeline failure")
        truth_rows = [row for row in rows if not row["failed"] and row["has_pixel_truth"]]
        if truth_rows:
            worst = max(truth_rows, key=lambda row: row["methods"]["stable_protection"]["metrics"]["ground_truth"]["paint_intrusion_ratio"] or 0.)
            selected[worst["index"]].append("largest synthetic paint intrusion")
    review = output / "review"
    review.mkdir(parents=True, exist_ok=True)
    sections = []
    selection = []
    for row in report["frames"]:
        if row["index"] not in selected:
            continue
        reasons = selected[row["index"]]
        selection.append({"index": row["index"], "scene_id": row["scene_id"], "frame_id": row["frame_id"], "reasons": reasons})
        figures = []
        if not row["failed"]:
            figures.append(row["artifacts"]["comparison"])
            figures.extend(value for key, value in row["artifacts"].items() if key.startswith("region_") and key.endswith("_comparison"))
        images = ''.join(f'<img loading="lazy" src="../{html.escape(path, quote=True)}">' for path in figures)
        sections.append(f'<section><h2>{row["index"]:03d} · {html.escape(row["scene_id"])}</h2>'
                        f'<p>{html.escape(", ".join(reasons))}</p>{images}</section>')
    video = '<video controls preload="metadata" src="../comparison.mp4"></video>' if (output / "comparison.mp4").is_file() else ''
    text = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Selected protection comparison</title><style>body{{font:16px system-ui;max-width:1400px;margin:30px auto;padding:0 20px;background:#17191d;color:#eee}}a{{color:#80caff}}img,video{{max-width:100%;height:auto}}section{{border-top:1px solid #888;margin-top:30px}}</style>
<h1>{html.escape(str(report["dataset"]))} · 精选保护合成对比</h1>
<p>每个场景展示首帧、中帧、末帧；合成数据额外展示新保护方案白漆侵入最高的帧。完整原始数组保留在本地运行目录，精选页面不包含这些大文件。</p>
<p>依次为原图、visible_mask 基线、未稳定投影带、稳定 protection_alpha。保护值代表保留当前原像素；真实缺漆和土壤被保留也会形成草地槽。公开/用户照片没有像素 GT，不能把输出连续称为分割准确。</p>
<p><a href="../report.json">完整统计与定义</a> · <a href="../timings.csv">逐帧耗时</a> · <a href="selected_frames.json">帧选择记录</a></p>
{video}{''.join(sections)}</html>'''
    (review / "index.html").write_text(text, encoding="utf-8", newline="\n")
    _write_json(review / "selected_frames.json", selection)


def iter_real_frames(manifest_path, *, resize=None):
    from experiments.evaluation.evaluate_calibrated import load_manifest
    payload, frames = load_manifest(manifest_path)
    previous_h, previous_scene = None, None
    for row in frames:
        image = _read_image(row["resolved_image_path"])
        matrix = np.asarray(row["world_to_image"], np.float64)
        if resize is not None:
            sx, sy = resize[0] / image.shape[1], resize[1] / image.shape[0]
            image = cv2.resize(image, tuple(resize), interpolation=cv2.INTER_LINEAR)
            matrix = np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]]) @ matrix
        same_scene = row["scene_id"] == previous_scene
        motion = matrix @ np.linalg.inv(previous_h) if same_scene else None
        metadata = {"input_mode": "world_to_image", "dataset": payload.get("dataset"),
                    "source_image_sha256": row["image_sha256"], "source_image_path": row["image_path"],
                    "manifest_sha256": _sha256(manifest_path), "timing_source": payload.get("timing_source"),
                    "source_url": row.get("source_url"), "resize": resize,
                    "calibration_source": row.get("calibration_source"), "pixel_ground_truth": False}
        metadata["motion_reference_source"] = "adjacent_transforms_from_same_supplied_calibration_H"
        yield ReplaySample(image, row["scene_id"], row["frame_id"], row["timestamp_ms"],
                           motion_h=motion, force_cut=row.get("force_cut", False), world_to_image=matrix,
                           segments_world=np.asarray(payload["segments_world"], np.float64), metadata=metadata)
        previous_h, previous_scene = matrix, row["scene_id"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "protection_compare")
    parser.add_argument("--suites", nargs="+", choices=("seven", "derived", "real", "synthetic"), default=["seven", "derived", "real", "synthetic"])
    parser.add_argument("--seven-manifest", type=Path)
    parser.add_argument("--real-manifest", type=Path, default=PROJECT_ROOT / "data" / "calibrated_demo" / "ts_worldcup.json")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--opencv-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.frames < 1 or args.fps <= 0 or args.opencv_threads < 1:
        parser.error("frames, fps and threads must be positive")
    cv2.setNumThreads(args.opencv_threads)
    datasets = []
    if "seven" in args.suites or "derived" in args.suites:
        from experiments.scenes.protection_scenes import iter_seven_roi_frames
        if "seven" in args.suites:
            datasets.append(("seven_static", iter_seven_roi_frames(args.seven_manifest, derived=False), 2.))
        if "derived" in args.suites:
            datasets.append(("seven_derived", iter_seven_roi_frames(args.seven_manifest, frames=args.frames, fps=args.fps, seed=args.seed, derived=True), args.fps))
    if "real" in args.suites:
        payload = json.loads(args.real_manifest.read_text(encoding="utf-8"))
        datasets.append(("ts_worldcup", iter_real_frames(args.real_manifest), float(payload.get("replay_fps", 25.))))
    if "synthetic" in args.suites:
        from experiments.scenes.protection_scenes import PROTECTION_CASES, iter_synthetic_protection_frames
        for case in args.cases or PROTECTION_CASES:
            if case not in PROTECTION_CASES:
                parser.error(f"Unknown synthetic case: {case}")
            datasets.append(("synthetic_" + case, iter_synthetic_protection_frames(case, frames=args.frames,
                             shape=(args.height, args.width), fps=args.fps, seed=args.seed), args.fps))
    summaries = []
    for name, samples, playback_fps in datasets:
        report = run_dataset(name, samples, args.output / name, fps=playback_fps, make_video=not args.no_video)
        summaries.append({"dataset": name, "report": name + "/report.json", **report["summary"]})
        print(json.dumps({"dataset": name, "successful_frames": report["summary"]["successful_frames"],
                          "failed_frames": report["summary"]["failed_frames"],
                          "pipeline_wall_ms": report["summary"]["pipeline_wall_ms"]}, indent=2))
    _write_json(args.output / "summary.json", {"methods": list(METHODS), "datasets": summaries})
    links = ''.join(f'<li><a href="{html.escape(row["dataset"], quote=True)}/index.html">{html.escape(row["dataset"])}</a></li>' for row in summaries)
    (args.output / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>Protection comparison</h1><ul>' + links + '</ul><a href="summary.json">Summary JSON</a>', encoding="utf-8", newline="\n")
    return 1 if any(row["failed_frames"] for row in summaries) else 0
