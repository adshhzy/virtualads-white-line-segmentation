"""Independent live timing, frozen-width lifecycle and sparse exact artifacts.

Warmup is never scored as live video. Full-parent and child-only methods share
the same explicitly frozen width profile, but own independent tracking state
and process calls. Only synthetic metadata carries physical/pixel truth, and
that metadata is never passed to an algorithm.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np

from experiments.evaluation.evaluate_calibrated import _jsonable, _label, _panel, _write_image, _write_json
from experiments.evaluation.evaluate_protection import (GT_FIELDS, SceneAdvertisement, _statistics,
    aligned_geometry_metrics, aligned_output_metrics, normalized_mask, protection_metrics)
from white_line.observations import LineGeometry
from white_line.protection_compositing import composite_ad


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("protection_v1", "full_parent", "child_only")
METHOD_LABELS = {"protection_v1": "Frozen protection v1", "full_parent": "Full parent / fixed width",
                 "child_only": "Child only / fixed width"}
REGION_IDS = ("center_midline", "left_penalty_front", "right_penalty_front")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths = list((ROOT / "white_line").rglob("*.py"))
    paths += list((ROOT / "core").rglob("*.py")) + list((ROOT / "core").rglob("*.c"))
    paths += list((ROOT / "experiments").rglob("*.py"))
    paths += list((ROOT / "examples").rglob("*.py"))
    paths += list((ROOT / "white_line" / "baselines").rglob("*.json"))
    paths += list((ROOT / "configs").rglob("*.json"))
    paths += [ROOT / "scripts/evaluation/run_full_line_compare.py"]
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(set(paths))}


def default_pipeline_factory(method, *, session_id, units, width_profile=None):
    if method == "protection_v1":
        from white_line.baselines.protection_v1.protection import ProtectedWhiteLineSegmenter
        return ProtectedWhiteLineSegmenter(estimate_motion=True)
    from white_line.full_line import FullLineSegmenter
    kwargs = dict(match_id=session_id, child_only=method == "child_only", estimate_motion=True,
                  coordinate_units=units)
    if width_profile is not None:
        kwargs["width_profile"] = width_profile
    return FullLineSegmenter(**kwargs)


def _segments3(value):
    if value is None:
        return None
    segments = np.asarray(value, np.float64)
    return np.concatenate((segments, np.zeros((*segments.shape[:-1], 1))), axis=-1) if segments.shape[-1] == 2 else segments


def _is_real(sample):
    return sample.metadata.get("kind") == "real_contiguous_broadcast_frames"


def _is_direct(sample):
    return sample.world_to_image is None


def algorithm_call(pipeline, method, sample, *, warmup=False, force_cut=False):
    """Explicit allow-list: synthetic truth and evaluation metadata cannot leak."""
    common = dict(scene_id=sample.scene_id, occlusion_mask=sample.occlusion_mask,
                  calibration_confidence=sample.metadata.get("calibration_confidence", 1.))
    if warmup and method != "protection_v1" and not _is_direct(sample):
        return pipeline.observe_warmup(sample.image, sample.frame_id, sample.timestamp_ms,
            world_to_image=sample.world_to_image, parent_segments_world=sample.parent_segments_world,
            segments_world=sample.segments_world, **common)
    common["force_cut"] = bool(sample.force_cut or force_cut)
    # Real-video methods independently estimate motion using their own identical
    # LK/RANSAC entry points. Published H is only a post-hoc diagnostic reference.
    if not _is_real(sample):
        common["motion_h"] = sample.motion_h
    if _is_direct(sample):
        if method != "protection_v1":
            common["parent_priors"] = sample.parent_priors
        return pipeline.process_projected(sample.image, sample.frame_id, sample.timestamp_ms,
                                           priors=sample.priors, **common)
    if method != "protection_v1":
        common["parent_segments_world"] = sample.parent_segments_world
    return pipeline.process(sample.image, sample.frame_id, sample.timestamp_ms,
                            world_to_image=sample.world_to_image,
                            segments_world=_segments3(sample.segments_world) if method == "protection_v1" else sample.segments_world,
                            **common)


def _geometry(value):
    return None if value is None else LineGeometry(value["p0"], value["p1"], value["width0"], value["width1"])


def geometry_changes(previous, current, motion_h):
    result = aligned_geometry_metrics(previous, current, motion_h)
    result["angle_change_degrees"] = None
    if result["available"]:
        before = _geometry(previous).transformed(motion_h)
        after = _geometry(current).aligned_to(before)
        cross = before.direction[0] * after.direction[1] - before.direction[1] * after.direction[0]
        result["angle_change_degrees"] = float(np.degrees(np.arctan2(abs(cross), abs(before.direction @ after.direction))))
    return result


def geometry_truth_error(geometry, region_id, sample):
    truth = sample.metadata.get("truth")
    if geometry is None or truth is None:
        return None
    index = REGION_IDS.index(region_id)
    endpoints = np.asarray(truth["child_endpoints_px"][index])
    widths = np.asarray(truth["child_widths_px"][index])
    expected = LineGeometry(*endpoints, *widths)
    observed = _geometry(geometry).aligned_to(expected)
    residual = np.stack((observed.p0 - expected.p0, observed.p1 - expected.p1)) @ expected.normal
    cross = expected.direction[0] * observed.direction[1] - expected.direction[1] * observed.direction[0]
    return {"normal_endpoint_mae_px": float(np.mean(np.abs(residual))),
            "angle_error_degrees": float(np.degrees(np.arctan2(abs(cross), abs(expected.direction @ observed.direction)))),
            "width_endpoint_mae_px": float(np.mean(np.abs(np.array([observed.width0, observed.width1]) - widths)))}


def compose_result(result, shape, method):
    alpha = np.zeros(shape, np.float32)
    records = []
    for region in result.regions:
        geometry = getattr(region, "protection_geometry", None)
        raw = getattr(region, "raw_protection_geometry", None)
        row = {"region_id": region.region_id, "bbox": region.bbox, "status": region.status,
               "geometry": geometry.to_dict() if geometry is not None else None,
               "projected_geometry": raw.to_dict() if raw is not None else None,
               "diagnostics": region.diagnostics, "timings_ms": region.timings_ms,
               "missing_alpha": False, "projected_width_max_abs_difference_px": None}
        if region.bbox is not None:
            x0, y0, x1, y1 = region.bbox
            if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
                raise ValueError("Region bbox must be clipped full-frame xyxy")
            value = region.protection_alpha
            if (value is None or value.dtype != np.float32 or value.shape != (y1 - y0, x1 - x0)
                    or not np.isfinite(value).all() or np.any(value < 0) or np.any(value > 1)):
                raise ValueError("Region protection alpha must be finite ROI-local float32 in [0,1]")
            np.maximum(alpha[y0:y1, x0:x1], value, out=alpha[y0:y1, x0:x1])
            row["missing_alpha"] = not np.any(value > 1e-5)
            diagnostic = region.diagnostics.get("protection", {})
            projected = diagnostic.get("projected_widths_px")
            output = diagnostic.get("output_widths_px")
            if projected is None and raw is not None:
                projected = [raw.width0, raw.width1]
            if output is None and geometry is not None:
                output = [geometry.width0, geometry.width1]
            if projected is not None and output is not None:
                row["projected_widths_px"] = list(projected)
                row["output_widths_px"] = list(output)
                row["projected_width_max_abs_difference_px"] = float(np.max(np.abs(np.asarray(projected) - output)))
            if method != "protection_v1" and row["projected_width_max_abs_difference_px"] != 0.:
                raise ValueError("New fixed-width path changed or failed to expose the projected endpoint widths")
        records.append(row)
    return alpha, records


def _sheet(image, ad_image, composites, alphas, panel_shape=(320, 200)):
    panels = [("Current original", image)] + [(METHOD_LABELS[key], composites[key]) for key in METHODS]
    panels += [("Shared ad layer", ad_image)] + [(key + " alpha", cv2.applyColorMap(np.rint(alphas[key] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)) for key in METHODS]
    tiles = [_label(_panel(value, *panel_shape), title) for title, value in panels]
    return np.vstack((np.hstack(tiles[:4]), np.hstack(tiles[4:])))


def _method_summary(rows, method):
    live = [row["methods"][method] for row in rows if row["phase"] == "live" and not row["failed"]]
    warmup = [row["methods"].get(method, {}) for row in rows if row["phase"] == "warmup" and not row["failed"]]
    truth = [row["metrics"]["ground_truth"] for row in live if row["metrics"]["ground_truth"] is not None]
    gt = None
    if truth:
        gt = {key: float(sum(row[key] for row in truth)) for key in truth[0] if key.endswith(("_mass", "_pixels"))}
        for name in ("paint", "foreground"):
            denominator = gt[name + "_ad_mass"]
            gt[name + "_intrusion_ratio"] = gt[name + "_intrusion_mass"] / denominator if denominator else None
        for name in ("unpainted_target", "missing_paint", "pale_soil", "outside_expected_footprint", "total_nonpaint"):
            denominator = gt[name + "_ad_mass"]
            gt[name + "_blocked_ratio"] = gt[name + "_blocked_mass"] / denominator if denominator else None
            gt[name + "_equivalent_blocked_pixels_per_frame"] = gt[name + "_equivalent_blocked_pixels"] / len(truth)
    geometry = [region for row in live for region in row["regions"] if region["bbox"] is not None]
    return {"live_frames": len(live), "live_process_ms": _statistics([row["process_ms"] for row in live]),
            "warmup_calls_ms": _statistics([row.get("process_ms") for row in warmup]),
            "warmup_shared_profile_frames": sum(row.get("shared_profile_from") is not None for row in warmup),
            "composite_ms": _statistics([row["composite_ms"] for row in live]),
            "compose_alpha_ms": _statistics([row["compose_alpha_ms"] for row in live]),
            "missing_target_count": sum(region["missing_alpha"] for region in geometry),
            "ground_truth_frames": len(truth), "ground_truth": gt,
            "alpha_change": _statistics([row["temporal"]["alpha_l1_over_union_mass"] for row in live]),
            "composite_change": _statistics([row["temporal"]["composite_mae_in_ad_overlap"] for row in live]),
            "temporal_missing_output_pairs": sum(row["temporal"]["missing_output"] for row in live),
            "normal_position_change_px": _statistics([region["temporal_geometry"]["normal_endpoint_mae_px"] for region in geometry]),
            "angle_change_degrees": _statistics([region["temporal_geometry"]["angle_change_degrees"] for region in geometry]),
            "width_change_px": _statistics([region["temporal_geometry"]["width_endpoint_mae_px"] for region in geometry]),
            "projected_width_difference_px": _statistics([region["projected_width_max_abs_difference_px"] for region in geometry]),
            "truth_normal_error_px": _statistics([region["geometry_truth"]["normal_endpoint_mae_px"] for region in geometry if region["geometry_truth"] is not None]),
            "truth_angle_error_degrees": _statistics([region["geometry_truth"]["angle_error_degrees"] for region in geometry if region["geometry_truth"] is not None])}


def summarize(records):
    return {"frames": len(records), "live_frames": sum(row["phase"] == "live" for row in records),
            "warmup_frames": sum(row["phase"] == "warmup" for row in records),
            "failed_frames": sum(row["failed"] for row in records),
            "cached_frames": sum(bool(row["artifacts"].get("arrays")) for row in records),
            "methods": {method: _method_summary(records, method) for method in METHODS}}


def _save_checkpoint(output, payload, reason):
    row, image, arrays = payload["row"], payload["image"], payload["arrays"]
    row.setdefault("selection_reasons", [])
    if reason not in row["selection_reasons"]:
        row["selection_reasons"].append(reason)
    if row["artifacts"].get("arrays"):
        return
    folder = output / "frames" / f'{row["index"]:05d}'
    _write_image(folder / "input.png", image)
    np.savez_compressed(folder / "arrays.npz", **arrays)
    row["artifacts"].update({"input": (folder / "input.png").relative_to(output).as_posix(),
                              "arrays": (folder / "arrays.npz").relative_to(output).as_posix()})
    row["npz_sha256"] = sha256(folder / "arrays.npz")
    row["input_png_sha256"] = sha256(folder / "input.png")
    composites = {method: arrays["composite__" + method] for method in METHODS}
    alphas = {method: arrays["alpha__" + method] for method in METHODS}
    _write_image(folder / "comparison.jpg", _sheet(image, arrays["ad_bgr"], composites, alphas))
    row["artifacts"]["comparison"] = (folder / "comparison.jpg").relative_to(output).as_posix()
    for index, target in enumerate(REGION_IDS):
        boxes = [region["bbox"] for method in METHODS for region in row["methods"][method]["regions"]
                 if region["region_id"] == target and region["bbox"] is not None]
        if not boxes:
            continue
        x0, y0 = np.min(np.asarray(boxes)[:, :2], axis=0)
        x1, y1 = np.max(np.asarray(boxes)[:, 2:], axis=0)
        shape = (max(240, min(400, 2 * (x1 - x0))), max(240, min(400, 2 * (y1 - y0))))
        preview = _sheet(image[y0:y1, x0:x1], arrays["ad_bgr"][y0:y1, x0:x1],
                         {key: value[y0:y1, x0:x1] for key, value in composites.items()},
                         {key: value[y0:y1, x0:x1] for key, value in alphas.items()}, shape)
        path = folder / f"region_{index}.jpg"
        _write_image(path, preview)
        row["artifacts"][f"region_{index}_comparison"] = path.relative_to(output).as_posix()


def run_dataset(name, samples, output, *, pipeline_factory=default_pipeline_factory, fps=30.,
                fallback_width=.12, save_every=15, make_video=True):
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Refusing to overwrite a non-empty comparison output directory")
    output.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    records, profiles = [], {}
    pipelines, current_session, frozen = {}, None, False
    ad_scene = SceneAdvertisement()
    previous_outputs, previous_geometry = {}, {}
    last_payload = worst_payload = None
    worst_score = -1.
    live_count, failed_previous = 0, False
    video = None
    try:
        for index, sample in enumerate(samples):
            session = str(sample.metadata.get("width_session_id", sample.scene_id))
            if session != current_session:
                if last_payload is not None:
                    _save_checkpoint(output, last_payload, "last live frame in width session")
                if worst_payload is not None:
                    _save_checkpoint(output, worst_payload, "largest full-parent GT paint intrusion in session")
                units = "normalized_pitch_chart" if _is_real(sample) else "metres"
                pipelines = {method: pipeline_factory(method, session_id=session, units=units)
                             for method in METHODS if method != "child_only" or _is_direct(sample)}
                frozen = _is_direct(sample)
                profiles[session] = {"mode": "pixel_priors_no_physical_calibration" if frozen else "world_width_warmup",
                                     "units": "pixels transported by input motion" if frozen else units,
                                     "warmup_frames": 0, "profile": None, "freeze_ms": None}
                current_session, live_count, failed_previous = session, 0, False
                previous_outputs, previous_geometry = {}, {}
                last_payload = worst_payload = None
                worst_score = -1.
                ad_scene = SceneAdvertisement()
            phase = sample.phase
            if phase not in ("warmup", "live"):
                raise ValueError("phase must be warmup or live")
            image = sample.image
            input_digest = hashlib.sha256(image.tobytes()).hexdigest()
            row = {"index": index, "scene_id": sample.scene_id, "width_session_id": session,
                   "frame_id": sample.frame_id, "timestamp_ms": sample.timestamp_ms, "phase": phase,
                   "force_cut": bool(sample.force_cut), "motion_h": sample.motion_h,
                   "image_size": [image.shape[1], image.shape[0]], "decoded_bgr_sha256": input_digest,
                   "metadata": sample.metadata, "priors": sample.priors, "parent_priors": sample.parent_priors,
                   "world_to_image": sample.world_to_image, "segments_world": sample.segments_world,
                   "parent_segments_world": sample.parent_segments_world,
                   "algorithm_motion_source": "independently_estimated_per_method" if _is_real(sample) else "same_supplied_generated_image_motion",
                   "has_pixel_truth": getattr(sample, "paint_gt", None) is not None,
                   "methods": {}, "artifacts": {}, "failed": False}
            try:
                if phase == "warmup":
                    profiles[session]["warmup_frames"] += 1
                    for method in METHODS:
                        if method == "child_only" and not _is_direct(sample):
                            row["methods"][method] = {"shared_profile_from": "full_parent", "process_ms": None}
                            continue
                        started = perf_counter()
                        result = algorithm_call(pipelines[method], method, sample, warmup=True)
                        elapsed = (perf_counter() - started) * 1000.
                        row["methods"][method] = {"process_ms": elapsed,
                            "warmup_diagnostics": result if isinstance(result, dict) else result.diagnostics}
                    previous_outputs, previous_geometry = {}, {}
                else:
                    if not frozen:
                        started = perf_counter()
                        profile = pipelines["full_parent"].freeze_widths(fallback_widths=fallback_width)
                        freeze_ms = (perf_counter() - started) * 1000.
                        started = perf_counter()
                        pipelines["child_only"] = pipeline_factory("child_only", session_id=session, units=units, width_profile=profile)
                        profiles[session].update({"profile": profile, "freeze_ms": freeze_ms,
                                                  "child_profile_load_ms": (perf_counter() - started) * 1000.,
                                                  "fallback_argument": fallback_width})
                        frozen = True
                    live_count += 1
                    row["live_index_in_session"] = live_count - 1
                    shift = (live_count - 1) % len(METHODS)
                    order = METHODS[shift:] + METHODS[:shift]
                    row["method_execution_order"] = list(order)
                    results, alphas, geometries = {}, {}, {}
                    cut = bool(sample.force_cut or failed_previous or live_count == 1)
                    if cut:
                        previous_outputs, previous_geometry = {}, {}
                    for method in order:
                        started = perf_counter()
                        result = algorithm_call(pipelines[method], method, sample, force_cut=failed_previous)
                        process_ms = (perf_counter() - started) * 1000.
                        started = perf_counter()
                        alpha, geometry_records = compose_result(result, image.shape[:2], method)
                        row["methods"][method] = {"process_ms": process_ms,
                            "compose_alpha_ms": (perf_counter() - started) * 1000.,
                            "pipeline_timings_ms": result.timings_ms, "diagnostics": result.diagnostics,
                            "regions": geometry_records}
                        results[method], alphas[method], geometries[method] = result, alpha, geometry_records
                    ad_image, ad_alpha = ad_scene.render(sample, results["protection_v1"].regions)
                    foreground = normalized_mask(sample.occlusion_mask, image.shape[:2])
                    valid = normalized_mask(sample.valid_mask, image.shape[:2], default=1.)
                    arrays = {"ad_bgr": ad_image, "ad_alpha": ad_alpha, "foreground_alpha": foreground, "valid_mask": valid}
                    for field_name in GT_FIELDS + ("parent_paint_gt", "parent_footprint_gt"):
                        value = getattr(sample, field_name, None)
                        if value is not None:
                            arrays["gt__" + field_name] = np.asarray(value).copy()
                    composites, next_geometry = {}, {}
                    for method in METHODS:
                        started = perf_counter()
                        composite, effective = composite_ad(image, ad_image, ad_alpha, alphas[method], foreground)
                        composite_ms = (perf_counter() - started) * 1000.
                        current = {"alpha": alphas[method], "composite": composite, "original": image,
                                   "ad_alpha": ad_alpha, "valid": valid}
                        row["methods"][method].update({"composite_ms": composite_ms,
                            "metrics": protection_metrics(alphas[method], effective, ad_alpha, image, composite, sample),
                            "temporal": aligned_output_metrics(previous_outputs.get(method), current, None if cut else sample.motion_h)})
                        for region in geometries[method]:
                            key = (method, region["region_id"])
                            region["temporal_geometry"] = geometry_changes(previous_geometry.get(key), region["geometry"], None if cut else sample.motion_h)
                            region["geometry_truth"] = geometry_truth_error(region["geometry"], region["region_id"], sample)
                            next_geometry[key] = region["geometry"]
                        arrays["alpha__" + method], arrays["composite__" + method] = alphas[method], composite
                        arrays["effective__" + method] = effective
                        composites[method], previous_outputs[method] = composite, current
                    previous_geometry = next_geometry
                    payload = {"row": row, "image": image.copy(), "arrays": arrays}
                    if live_count == 1 or (live_count - 1) % save_every == 0 or sample.force_cut:
                        _save_checkpoint(output, payload, "first / periodic / scene-cut live checkpoint")
                    score = row["methods"]["full_parent"]["metrics"]["ground_truth"]
                    score = -1. if score is None else score["paint_intrusion_ratio"]
                    if score is not None and score > worst_score:
                        worst_score, worst_payload = score, payload
                    last_payload = payload
                    if make_video:
                        if video is None:
                            video = cv2.VideoWriter(str(output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
                            if not video.isOpened():
                                raise RuntimeError("Cannot open comparison video")
                        video.write(_panel(_sheet(image, ad_image, composites, alphas), 1280, 720))
                if hashlib.sha256(image.tobytes()).hexdigest() != input_digest:
                    raise ValueError("An algorithm modified the shared original input pixels")
                failed_previous = False
            except Exception as error:
                row.update({"failed": True, "error_type": type(error).__name__, "error": str(error)})
                previous_outputs, previous_geometry = {}, {}
                failed_previous = True
                ad_scene.scene = None
            records.append(row)
        if last_payload is not None:
            _save_checkpoint(output, last_payload, "last live frame in width session")
        if worst_payload is not None:
            _save_checkpoint(output, worst_payload, "largest full-parent GT paint intrusion in session")
    finally:
        if video is not None:
            video.release()
    if not records:
        raise ValueError("No frames in dataset")
    final_hashes = source_hashes()
    if final_hashes != hashes:
        raise RuntimeError("Implementation changed during replay")
    records = _jsonable(records)
    for row in records:
        _write_json(output / "frames" / f'{row["index"]:05d}' / "result.json", row)
    kinds = {row["metadata"].get("kind") for row in records}
    report = {"schema_version": "full-line-comparison-v1", "dataset": name,
              "created_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": hashes,
              "source_sha256_at_end": final_hashes,
              "methods": list(METHODS), "baseline_tag": "protection-alpha-v1", "baseline_commit": "143c5155829d2318898f0cf6787f155e3188c2f7",
              "opencv_version": cv2.__version__, "opencv_threads": cv2.getNumThreads(), "platform": platform.platform(),
              "fps_for_playback": fps, "width_profiles": profiles, "summary": summarize(records), "frames": records,
              "cache_policy": {"type": "sparse_exact_checkpoints", "every_live_frames": save_every,
                  "includes": ["first", "periodic", "last", "scene cut", "largest GT intrusion"],
                  "all_frame_input_hashes_and_metrics": True, "numeric_pixel_audit_scope": "cached checkpoints only; all records and summary totals are checked"},
              "motion_reference": {"independent_of_calibration": False if "real_contiguous_broadcast_frames" in kinds else True if kinds <= {"synthetic", "derived_photo"} else None,
                  "description": "TS alignment uses adjacent published calibration H, not independent motion truth. Algorithms independently estimate image motion on TS. Generated scenes use their known image warp."},
              "notes": [
                  "Each method owns an independent instance and timed live process call; call order rotates each frame. Warmup and width freeze are excluded from live timing.",
                  "Child-only uses the exact frozen width profile estimated by full-parent warmup; shared calibration cost is reported once, never presented as independent child calibration.",
                  "Synthetic truth is evaluation-only and is never passed into algorithm or profile construction. Explicit fallback width is a configured nominal value, not an estimated result.",
                  "TS uses a normalized pitch chart, not surveyed metres; its width profile is not physical-width ground truth. Only ten warmup frames per clip may leave some target widths on explicit fallback.",
                  "The seven crops have no outside-parent pixels or physical calibration: parent=child, fixed original pixel priors move only with the supplied image transform.",
                  "All methods share the current original frame, ad texture, ad opacity and foreground alpha. Protection retains original pixels; missing-paint or outside-footprint blockage is a cost.",
                  "Only synthetic child-paint labels authorize intrusion/blockage accuracy metrics. Photo/real-video temporal changes are proxies, with explicit missing counts.",
                  "Full-resolution arrays are cached sparsely to limit disk use. Numerical pixel audits cover those checkpoints; per-frame metrics/hash/JSON and all live preview frames are retained.",
                  "CPU reference compositing, generation, scoring, serialization and video encoding are excluded from independent segmentation process times."]}
    report = _jsonable(report)
    _write_json(output / "report.json", report)
    fields = ("index", "scene_id", "phase", "frame_id", "method", "process_ms", "composite_ms", "failed", "projected_width_max_abs_difference_px")
    with (output / "timings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            for method in METHODS:
                values = row["methods"].get(method, {})
                widths = [region["projected_width_max_abs_difference_px"] for region in values.get("regions", []) if region["projected_width_max_abs_difference_px"] is not None]
                writer.writerow({**{key: row[key] for key in ("index", "scene_id", "phase", "frame_id", "failed")},
                    "method": method, "process_ms": values.get("process_ms"), "composite_ms": values.get("composite_ms"),
                    "projected_width_max_abs_difference_px": max(widths) if widths else None})
    render_review(output, report)
    return report


def render_review(output, report):
    review = output / "review"
    review.mkdir(parents=True, exist_ok=True)
    sections = []
    for row in report["frames"]:
        if not row["artifacts"].get("comparison") and not row["failed"]:
            continue
        images = [value for key, value in row["artifacts"].items() if key == "comparison" or key.endswith("_comparison")]
        figures = ''.join(f'<img loading="lazy" src="../{html.escape(value, quote=True)}">' for value in images)
        sections.append(f'<section><h2>{row["index"]:03d} · {html.escape(row["scene_id"])} · {html.escape(row["phase"])}</h2>'
                        f'<p>{html.escape(str(row.get("selection_reasons", row.get("error", ""))))}</p>{figures}</section>')
    video = '<video controls preload="metadata" src="../comparison.mp4"></video>' if (output / "comparison.mp4").is_file() else ''
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Full-parent fixed-width comparison</title><style>body{{font:16px system-ui;max-width:1450px;margin:25px auto;padding:0 20px;background:#17191d;color:#eee}}a{{color:#80caff}}img,video{{max-width:100%;height:auto}}section{{border-top:1px solid #888;margin-top:25px}}pre{{white-space:pre-wrap}}</style>
<h1>{html.escape(report["dataset"])} · 完整父线与固定线宽对比</h1><p>依次：原图、冻结 protection-alpha-v1、完整父线、仅子线消融。新两法使用同一冻结宽度配置。视频只含直播评分帧；预热单列且不混入耗时/效果统计。</p>
<p>七张裁图没有父线外部支持或物理宽度真值。TS 使用归一化球场坐标图表；相邻标定 H 仅用于代理对齐，不能充当独立运动真值。合成标签只参与评分。</p>
<p><a href="../report.json">完整指标与生命周期</a> · <a href="../timings.csv">逐帧独立耗时</a></p>
<details><summary>Summary</summary><pre>{html.escape(json.dumps(report["summary"], ensure_ascii=False, indent=2))}</pre></details>{video}{''.join(sections)}</html>'''
    (review / "index.html").write_text(body, encoding="utf-8", newline="\n")
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><a href="review/index.html">精选对比与完整统计</a>', encoding="utf-8", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/full_line_release")
    parser.add_argument("--suites", nargs="+", choices=("seven", "derived", "real", "synthetic"), default=["seven", "derived", "real", "synthetic"])
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--live-frames", type=int, default=30)
    parser.add_argument("--real-warmup-frames", type=int, default=10)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--real-manifest", type=Path, default=ROOT / "data/calibrated_demo/ts_worldcup.json")
    parser.add_argument("--fallback-width", type=float, default=.12)
    parser.add_argument("--save-every", type=int, default=15)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    if args.warmup_frames < 0 or args.live_frames < 1 or args.save_every < 1 or args.fps <= 0:
        parser.error("Invalid warmup/live/cache/fps values")
    cv2.setNumThreads(1)
    from experiments.scenes.full_line_scenes import FULL_LINE_CASES, iter_full_line_sequence, iter_real_full_line_frames, iter_seven_full_line_frames
    datasets = []
    if "seven" in args.suites:
        datasets.append(("seven_static", iter_seven_full_line_frames(derived=False), 2.))
    if "derived" in args.suites:
        datasets.append(("seven_derived", iter_seven_full_line_frames(warmup_frames=args.warmup_frames,
                         live_frames=args.live_frames, fps=args.fps, seed=args.seed), args.fps))
    if "real" in args.suites:
        datasets.append(("ts_worldcup", iter_real_full_line_frames(args.real_manifest, warmup_frames=args.real_warmup_frames), 25.))
    if "synthetic" in args.suites:
        for case in args.cases or FULL_LINE_CASES:
            if case not in FULL_LINE_CASES:
                parser.error(f"Unknown synthetic case {case}")
            datasets.append(("synthetic_" + case, iter_full_line_sequence(case, warmup_frames=args.warmup_frames,
                live_frames=args.live_frames, shape=(args.height, args.width), fps=args.fps, seed=args.seed), args.fps))
    summaries = []
    for name, samples, playback_fps in datasets:
        report = run_dataset(name, samples, args.output / name, fps=playback_fps,
                             fallback_width=args.fallback_width, save_every=args.save_every, make_video=not args.no_video)
        summaries.append({"dataset": name, **report["summary"]})
        print(json.dumps({"dataset": name, "live_frames": report["summary"]["live_frames"],
                          "failed_frames": report["summary"]["failed_frames"],
                          "process_ms": {key: value["live_process_ms"] for key, value in report["summary"]["methods"].items()}}, indent=2), flush=True)
    _write_json(args.output / "summary.json", {"methods": list(METHODS), "datasets": summaries})
    links = ''.join(f'<li><a href="{html.escape(row["dataset"], quote=True)}/review/index.html">{html.escape(row["dataset"])}</a></li>' for row in summaries)
    (args.output / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>Full-line comparison</h1><ul>' + links + '</ul>', encoding="utf-8", newline="\n")
    return int(any(row["failed_frames"] for row in summaries))
