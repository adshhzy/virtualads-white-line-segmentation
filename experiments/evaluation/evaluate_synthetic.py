"""Controlled synthetic sequence evaluation, explicitly NOT real-football validation.

Every method is replayed independently on identical generated pixels. Ground
truth is produced by the scene generator, never by another detector. Timings
exclude generation, scoring, visualization and file I/O, and include current-
frame LocalLineObserver visibility for every method.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np

from white_line.baseline import BaselineDetector
from experiments.evaluation.compare import _source_hashes
from white_line.fixed import FixedDetector
from white_line.local_evidence import LocalLineObserver
from experiments.legacy.observations import LineGeometry, blend_geometry, geometry_from_mask, render_band
from white_line.tracker import TemporalLineTracker


CASES = ("pan_zoom", "worn_occlusion", "absence_cut")
METHODS = ("fixed", "simple_ema", "tracker_auto", "tracker_known_motion")


@dataclass
class SyntheticFrame:
    image: np.ndarray
    geometry: LineGeometry | None
    geometry_mask: np.ndarray
    visible_mask: np.ndarray
    occlusion_mask: np.ndarray
    motion_h: np.ndarray | None
    cut: bool
    event: str
    frame_id: int
    timestamp_ms: float


@dataclass
class Prediction:
    geometry: LineGeometry | None
    geometry_mask: np.ndarray
    visible_mask: np.ndarray
    status: str
    elapsed_ms: float
    measured: bool
    motion: dict | None = None
    timings_ms: dict | None = None
    reason: str = ""
    reset_reason: str = ""
    visibility_status: str = ""


def analytic_band(shape, geometry):
    """Independent pixel-centre rasterizer used only by the scene generator."""
    mask = np.zeros(shape, np.uint8)
    if geometry is None:
        return mask
    yy, xx = np.indices(shape, dtype=np.float64)
    points = np.stack([xx, yy], axis=-1)
    vector = geometry.p1 - geometry.p0
    length = float(np.linalg.norm(vector))
    direction = vector / length
    normal = np.array([-direction[1], direction[0]])
    along = (points - geometry.p0) @ direction / length
    width = geometry.width0 + along * (geometry.width1 - geometry.width0)
    distance = np.abs((points - geometry.p0) @ normal)
    mask[distance <= np.maximum(.5, width) * .5] = 255
    return mask


def _field_texture(shape, rng, worn=False, feature_scale=1.):
    h, w = shape
    texture = rng.normal(0, 15, (h, w)).astype(np.float32)
    texture = cv2.GaussianBlur(texture, (3, 3), .6)
    image = np.stack([34 + .5 * texture, 97 + texture, 40 + .65 * texture], axis=-1)
    # Mowing stripes and sparse irregular turf texture give distributed 2-D flow support.
    yy, xx = np.indices(shape)
    image += (7 * np.sin(xx / (23. * feature_scale)))[:, :, None]
    image = np.clip(image, 0, 255).astype(np.uint8)
    for _ in range(90):
        x, y = int(rng.integers(w)), int(rng.integers(h))
        color = (int(rng.integers(18, 65)), int(rng.integers(60, 130)), int(rng.integers(20, 75)))
        cv2.circle(image, (x, y), max(1, round(int(rng.integers(1, 4)) * feature_scale)), color, -1)
    if worn:
        for _ in range(15):
            x, y = int(rng.integers(w)), int(rng.integers(h))
            cv2.ellipse(image, (x, y), (max(1, round(int(rng.integers(8, 27)) * feature_scale)),
                                      max(1, round(int(rng.integers(5, 18)) * feature_scale))),
                        int(rng.integers(180)), 0, 360, (52, 84, 103), -1)
    return image


def generate_sequence(case, frames=40, shape=(192, 256), fps=30., seed=20261024):
    if case not in CASES:
        raise ValueError("Unknown synthetic case: " + case)
    if not isinstance(frames, int) or isinstance(frames, bool) or frames < 8:
        raise ValueError("frames must be an integer >= 8")
    if len(shape) != 2 or any(not isinstance(v, int) or v < 64 for v in shape):
        raise ValueError("shape must contain integer height/width >= 64")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    case_index = CASES.index(case)
    rng = np.random.default_rng(seed + case_index * 1000)
    h, w = shape
    feature_scale = min(h / 192., w / 256.)
    background = _field_texture((h * 2, w * 2), rng, worn=case != "pan_zoom", feature_scale=feature_scale)
    after_cut = _field_texture((h * 2, w * 2), rng, worn=True, feature_scale=feature_scale)
    # A large, different shot structure ensures this is a controlled cut case.
    after_cut[:h, :, :] = (75, 36, 28)
    after_cut[h:, :, :] = (25, 54, 78)
    base = LineGeometry([w * .44, 0], [w * .57, h - 1], 4. * feature_scale, 5. * feature_scale)
    source_crop = np.array([[1., 0, -w / 2], [0, 1., -h / 2], [0, 0, 1.]])
    holes = np.zeros(shape, np.uint8)
    if case == "worn_occlusion":
        # Missing paint has no visible label; underlying ideal geometry remains.
        holes[int(h * .18):int(h * .22), :] = 255
        holes[int(h * .69):int(h * .75), :] = 255
    result, previous_transform = [], None
    cut_index = max(1, int(frames * .65)) if case == "absence_cut" else None
    for index in range(frames):
        fraction = index / max(frames - 1, 1)
        scale = 1. + .10 * fraction
        dx = (16. * fraction + 2. * math.sin(fraction * math.pi * 2)) * w / 256.
        dy = -7. * fraction * h / 192.
        transform = np.array([[scale, 0., dx + (1 - scale) * w / 2],
                              [0., scale, dy + (1 - scale) * h / 2], [0., 0., 1.]])
        cut = index == cut_index
        in_cut_shot = cut_index is not None and index >= cut_index
        source = after_cut if in_cut_shot else background
        frame = cv2.warpPerspective(source, transform @ source_crop, (w, h),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        present = not (case == "absence_cut" and (
            int(frames * .35) <= index < int(frames * .5) or in_cut_shot))
        geometry = base.transformed(transform) if present else None
        geometric = analytic_band(shape, geometry)
        visible = geometric.copy()
        warped_holes = cv2.warpPerspective(holes, transform, (w, h), flags=cv2.INTER_NEAREST)
        visible[warped_holes != 0] = 0
        frame[visible != 0] = (228, 233, 230)
        occlusion = np.zeros(shape, np.uint8)
        event = "visible" if present else "target_absent"
        if case == "worn_occlusion" and .25 <= fraction < .53:
            center = geometry.midpoint
            x0, x1 = max(0, int(center[0] - 13 * feature_scale)), min(w, int(center[0] + 13 * feature_scale))
            y0 = int(h * (.25 + .12 * math.sin(fraction * 5)))
            y1 = min(h, y0 + int(h * .27))
            occlusion[y0:y1, x0:x1] = 255
            frame[occlusion != 0] = (125, 48, 36)
            # Small white sleeve is a deliberate photometric confounder.
            frame[y0:y0 + max(1, round(5 * feature_scale)), x0:x1] = (220, 220, 220)
            visible[occlusion != 0] = 0
            event = "partial_occlusion"
        if case == "worn_occlusion" and .55 <= fraction < .65:
            dilation = max(3, round(9 * feature_scale)) | 1
            occlusion = cv2.dilate(geometric, np.ones((dilation, dilation), np.uint8))
            clean = cv2.warpPerspective(background, transform @ source_crop, (w, h),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            frame[occlusion != 0] = clean[occlusion != 0]
            visible[:] = 0
            event = "complete_observation_dropout"
        if cut:
            event = "cut_to_target_absent"
        noise = rng.normal(0, .8, frame.shape)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        motion = None if index == 0 or cut else transform @ np.linalg.inv(previous_transform)
        result.append(SyntheticFrame(frame, geometry, geometric, visible, occlusion,
                                     motion, cut, event, index, index * 1000. / fps))
        previous_transform = transform
    return result


def replay(sequence, method, *, oracle_occlusion=False, ema_alpha=.3, ema_hold_ms=160.):
    if method not in METHODS + ("legacy",):
        raise ValueError("Unknown replay method: " + method)
    detector = BaselineDetector() if method == "legacy" else FixedDetector()
    observer = LocalLineObserver()
    tracker = TemporalLineTracker(detector=detector) if method.startswith("tracker_") else None
    previous, last_seen = None, None
    outputs = []
    for sample in sequence:
        occlusion = sample.occlusion_mask if oracle_occlusion else None
        started = perf_counter_ns()
        if tracker is not None:
            # Initialization is disclosed synthetic geometry assistance, and only
            # seeds the first frame. The observer must verify its current pixels.
            prediction = tracker.process(
                sample.image, sample.frame_id, sample.timestamp_ms,
                initial_geometry=sequence[0].geometry if sample.frame_id == 0 else None,
                motion_h=sample.motion_h if method == "tracker_known_motion" else None,
                occlusion_mask=occlusion)
            geometry, band, visible = prediction.geometry, prediction.geometry_band, prediction.visible_mask
            status, measured = prediction.status, prediction.measured
        else:
            band = detector.detect(sample.image)
            geometry = geometry_from_mask(band)
            measured = geometry is not None
            status = "DETECTED" if measured else "EMPTY"
            if method == "simple_ema":
                if measured:
                    previous = geometry if previous is None else blend_geometry(previous, geometry, ema_alpha)
                    last_seen = sample.timestamp_ms
                    status = "TRACKING"
                elif previous is not None and sample.timestamp_ms - last_seen <= ema_hold_ms:
                    status = "HELD"
                else:
                    previous, status = None, "EMPTY"
                geometry = previous
                band = render_band(sample.image.shape, geometry)
            visible = (observer.visible_mask(sample.image, geometry, occlusion_mask=occlusion)
                       if geometry is not None else np.zeros(sample.image.shape[:2], np.uint8))
            visible[band == 0] = 0
        elapsed = (perf_counter_ns() - started) / 1e6
        # Preserve diagnostic metadata outside the measured algorithm call.
        diagnostics = {}
        if tracker is not None:
            diagnostics = {
                "motion": dict(getattr(prediction, "motion", {}) or {}),
                "timings_ms": dict(getattr(prediction, "timings_ms", {}) or {}),
                "reason": getattr(prediction, "reason", ""),
                "reset_reason": getattr(prediction, "reset_reason", ""),
                "visibility_status": getattr(prediction, "visibility_status", ""),
            }
        outputs.append(Prediction(geometry, band, visible, status, elapsed, measured, **diagnostics))
    return outputs


def mask_iou(prediction, truth):
    predicted, expected = prediction != 0, truth != 0
    union = int(np.count_nonzero(predicted | expected))
    intersection = int(np.count_nonzero(predicted & expected))
    return (1. if union == 0 else intersection / union), intersection, union


def _normal_errors(predicted, truth):
    points = truth.p0 + np.linspace(.05, .95, 16)[:, None] * (truth.p1 - truth.p0)
    denominator = float(predicted.normal @ truth.normal)
    if abs(denominator) < .1:
        return None, None
    errors = ((predicted.p0 - points) @ predicted.normal) / denominator
    intersections = points + errors[:, None] * truth.normal
    width_errors = np.abs(predicted.widths_at(intersections) - truth.widths_at(points))
    return errors, width_errors


def score_sequence(sequence, predictions, case, method):
    rows = []
    diagonal = float(np.hypot(*sequence[0].image.shape[:2]))
    for index, (sample, prediction) in enumerate(zip(sequence, predictions)):
        present = sample.geometry is not None
        predicted = prediction.geometry is not None and bool(np.any(prediction.geometry_mask))
        giou, gintersection, gunion = mask_iou(prediction.geometry_mask, sample.geometry_mask)
        viou, vintersection, vunion = mask_iou(prediction.visible_mask, sample.visible_mask)
        errors, widths = (_normal_errors(prediction.geometry, sample.geometry)
                          if present and predicted else (None, None))
        center_error = min(diagonal, float(np.mean(np.abs(errors)))) if errors is not None else None
        width_error = float(np.mean(widths)) if widths is not None else None
        jitter = jitter_rms = None
        jitter_eligible = index > 0 and present and sequence[index - 1].geometry is not None and not sample.cut
        if jitter_eligible and predicted and predictions[index - 1].geometry is not None and sample.motion_h is not None:
            warped = predictions[index - 1].geometry.transformed(sample.motion_h)
            before, _ = _normal_errors(warped, sample.geometry)
            if before is not None and errors is not None:
                jitter = float(np.mean(errors - before))
                jitter_rms = float(np.sqrt(np.mean((errors - before) ** 2)))
        # Missing target predictions remain failures: IoU=0 and an explicit
        # diagonal centre penalty. Conditional errors are named separately.
        is_tracker = method.startswith("tracker_")
        motion = (prediction.motion or {}) if is_tracker else {}
        stages = (prediction.timings_ms or {}) if is_tracker else {}
        rows.append({
            "case": case, "method": method, "frame_id": sample.frame_id,
            "timestamp_ms": sample.timestamp_ms, "event": sample.event, "cut": sample.cut,
            "status": prediction.status, "measured": prediction.measured,
            "target_present": present, "prediction_present": predicted,
            "missing": bool(present and not predicted), "false_positive": bool(not present and predicted),
            "geometry_iou": giou, "visible_iou": viou,
            "geometry_intersection": gintersection, "geometry_union": gunion,
            "visible_intersection": vintersection, "visible_union": vunion,
            "visible_gt_nonempty": bool(np.any(sample.visible_mask)),
            "center_error_conditional_px": center_error, "width_error_conditional_px": width_error,
            "center_error_penalized_px": (center_error if center_error is not None else diagonal) if present else None,
            "width_error_penalized_px": (width_error if width_error is not None else sample.geometry.width) if present else None,
            "motion_compensated_error_change_px": jitter, "jitter_pair_eligible": jitter_eligible,
            "motion_compensated_residual_change_rms_px": jitter_rms,
            "occluded_false_pixels": int(np.count_nonzero((prediction.visible_mask != 0) & (sample.occlusion_mask != 0))),
            "latency_ms": prediction.elapsed_ms,
            "motion_valid": motion.get("valid"),
            "motion_reason": motion.get("reason"),
            "observation_reason": prediction.reason if is_tracker else None,
            "reset_reason": prediction.reset_reason if is_tracker else None,
            "visibility_status": prediction.visibility_status if is_tracker else None,
            "tracker_motion_ms": stages.get("motion"),
            "tracker_observation_ms": stages.get("observation"),
            "tracker_reacquire_ms": stages.get("reacquire"),
            "tracker_visibility_ms": stages.get("visibility"),
        })
    return rows


def _mean(rows, key, predicate=lambda row: True):
    values = [row[key] for row in rows if predicate(row) and row[key] is not None]
    return float(np.mean(values)) if values else None


def summarize(rows, fps):
    latencies = np.array([row["latency_ms"] for row in rows])
    present = sum(row["target_present"] for row in rows)
    absent = len(rows) - present
    changes = [row["motion_compensated_error_change_px"] for row in rows
               if row["motion_compensated_error_change_px"] is not None]
    change_rms = [row["motion_compensated_residual_change_rms_px"] for row in rows
                  if row["motion_compensated_residual_change_rms_px"] is not None]
    cut_runs = []
    for index, row in enumerate(rows):
        if row["cut"]:
            length = 0
            for later in rows[index:]:
                if later["case"] != row["case"] or later["target_present"] or not later["prediction_present"]:
                    break
                length += 1
            cut_runs.append({"case": row["case"], "frame_id": row["frame_id"],
                             "initial_ghost_frames": length, "initial_ghost_ms": length * 1000. / fps})
    result = {
        "frames": len(rows), "target_frames": present, "no_target_frames": absent,
        "latency_ms": {"p50": float(np.percentile(latencies, 50)),
                       "p95": float(np.percentile(latencies, 95)), "p99": float(np.percentile(latencies, 99)),
                       "mean": float(latencies.mean()), "max": float(latencies.max())},
        "deadline_violations": int(np.count_nonzero(latencies > 1000. / fps)),
        "missing_count": sum(row["missing"] for row in rows),
        "false_positive_count": sum(row["false_positive"] for row in rows),
        "missing_rate_on_target_frames": sum(row["missing"] for row in rows) / present if present else None,
        "false_positive_rate_on_absent_frames": sum(row["false_positive"] for row in rows) / absent if absent else None,
        "geometry_iou_mean_all_frames": _mean(rows, "geometry_iou"),
        "geometry_iou_mean_target_frames": _mean(rows, "geometry_iou", lambda r: r["target_present"]),
        "visible_iou_mean_all_frames": _mean(rows, "visible_iou"),
        "visible_iou_mean_nonempty_gt": _mean(rows, "visible_iou", lambda r: r["visible_gt_nonempty"]),
        "center_mae_conditional_px": _mean(rows, "center_error_conditional_px"),
        "center_mae_penalized_px": _mean(rows, "center_error_penalized_px"),
        "width_mae_conditional_px": _mean(rows, "width_error_conditional_px"),
        "width_mae_penalized_px": _mean(rows, "width_error_penalized_px"),
        "motion_compensated_error_change_std_px": float(np.std(changes)) if len(changes) >= 2 else None,
        "motion_compensated_residual_change_rms_px": float(np.sqrt(np.mean(np.square(change_rms)))) if change_rms else None,
        "jitter_valid_pairs": len(changes),
        "jitter_eligible_pairs": sum(row["jitter_pair_eligible"] for row in rows),
        "occluded_false_pixels": sum(row["occluded_false_pixels"] for row in rows),
        "status_counts": dict(Counter(row["status"] for row in rows)), "cuts": cut_runs,
    }
    for kind in ("geometry", "visible"):
        union = sum(row[kind + "_union"] for row in rows)
        result[kind + "_micro_iou"] = (sum(row[kind + "_intersection"] for row in rows) / union) if union else 1.
    return result


def _panel(frame, geometry_mask, visible_mask, title, detail):
    # Preview resolution is independent from evaluation resolution. Never retain
    # multiple 1080p multi-panel frames merely to encode a comparison video.
    scale = min(1., 384. / frame.shape[1], 288. / frame.shape[0])
    if scale < 1.:
        size = (max(2, int(frame.shape[1] * scale) // 2 * 2),
                max(2, int(frame.shape[0] * scale) // 2 * 2))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        geometry_mask = cv2.resize(geometry_mask, size, interpolation=cv2.INTER_NEAREST)
        visible_mask = cv2.resize(visible_mask, size, interpolation=cv2.INTER_NEAREST)
    image = frame.copy()
    image[geometry_mask != 0] = (image[geometry_mask != 0] * .55 + np.array([20, 40, 245]) * .45).astype(np.uint8)
    image[visible_mask != 0] = (image[visible_mask != 0] * .5 + np.array([70, 240, 60]) * .5).astype(np.uint8)
    panel = np.full((frame.shape[0] + 48, frame.shape[1], 3), 245, np.uint8)
    for y, text in ((17, title), (36, detail)):
        scale = min(.47, (frame.shape[1] - 12) / max(1., cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1., 1)[0][0]))
        cv2.putText(panel, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), 1, cv2.LINE_AA)
    panel[48:] = image
    return panel


def _comparison_frame(case, sample, methods, predictions):
    panels = [_panel(sample.image, sample.geometry_mask, sample.visible_mask,
                     f"GT {case} #{sample.frame_id}", sample.event)]
    for method in methods:
        prediction = predictions[case][method][sample.frame_id]
        panels.append(_panel(sample.image, prediction.geometry_mask, prediction.visible_mask,
                             method, f"{prediction.status} {prediction.elapsed_ms:.2f}ms"))
    return np.concatenate(panels, axis=1)


def _write_video(path, frames, fps, codec):
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("Cannot write an empty video")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.mp4")
    height, width = first.shape[:2]
    if width % 2 or height % 2:
        raise ValueError("Video frame dimensions must be even")
    writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
    count = 0
    try:
        if not writer.isOpened():
            raise RuntimeError("Video encoder failed to open: " + codec)
        writer.write(first)
        count = 1
        for frame in frames:
            if frame.shape != first.shape or frame.dtype != np.uint8:
                raise ValueError("Inconsistent video frame shape/dtype")
            writer.write(frame)
            count += 1
    finally:
        writer.release()
    if not partial.is_file() or partial.stat().st_size == 0:
        raise RuntimeError("Encoder produced no video")
    capture = cv2.VideoCapture(str(partial))
    decoded = 0
    try:
        if not capture.isOpened():
            raise RuntimeError("Encoded MP4 cannot be reopened")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise RuntimeError("Encoded video dimensions changed")
            decoded += 1
    finally:
        capture.release()
    if decoded != count:
        raise RuntimeError(f"Video frame count mismatch: expected {count}, decoded {decoded}")
    if path.exists():
        raise FileExistsError(path)
    partial.replace(path)
    return {"path": path.name, "frames": count, "decoded_frames": decoded,
            "width": width, "height": height, "fps": fps, "codec": codec}


def evaluate_synthetic(output_path, *, frames=40, width=256, height=192, fps=30., seed=20261024,
                       cases=CASES, include_legacy=False, oracle_occlusion=False,
                       ema_alpha=.3, ema_hold_ms=160., threads=1, codec="mp4v"):
    if not cases or any(case not in CASES for case in cases) or len(set(cases)) != len(cases):
        raise ValueError("cases must be a nonempty unique selection of known cases")
    if width % 2 or height % 2:
        raise ValueError("width and height must be even")
    if not math.isfinite(ema_alpha) or not 0 < ema_alpha <= 1 or not math.isfinite(ema_hold_ms) or ema_hold_ms < 0:
        raise ValueError("Invalid EMA settings")
    if not isinstance(threads, int) or threads < 0 or len(codec) != 4 or not codec.isascii():
        raise ValueError("threads must be nonnegative; codec must have four ASCII characters")
    output = Path(output_path).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Synthetic output must be a new or empty directory: " + str(output))
    # Resolve all planned destinations before writing. No overwrite or directory cleanup.
    planned = ["report.json", "frames.csv", "metrics.csv", "comparison.mp4", "contact_sheet.jpg"]
    planned += [f"{case}/{name}" for case in cases for name in ("input.mp4", "sequence.npz", "ground_truth.json")]
    for relative in planned:
        if output not in (output / relative).resolve().parents:
            raise ValueError("Output path escapes destination: " + relative)
    sequences = {case: generate_sequence(case, frames, (height, width), fps, seed) for case in cases}
    output.mkdir(parents=True, exist_ok=True)
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(threads)
    methods = METHODS + (("legacy",) if include_legacy else ())
    predictions, all_rows = {}, []
    try:
        for case, sequence in sequences.items():
            predictions[case] = {}
            for method in methods:
                print(f"synthetic {case}: {method} ({len(sequence)} frames)", flush=True)
                result = replay(sequence, method, oracle_occlusion=oracle_occlusion,
                                ema_alpha=ema_alpha, ema_hold_ms=ema_hold_ms)
                predictions[case][method] = result
                all_rows.extend(score_sequence(sequence, result, case, method))
    finally:
        cv2.setNumThreads(previous_threads)
    artifacts, rows_for_sheet = {}, []
    for case, sequence in sequences.items():
        directory = output / case
        directory.mkdir()
        np.savez_compressed(directory / "sequence.npz",
                            frames=np.stack([sample.image for sample in sequence]),
                            geometry_mask=np.stack([sample.geometry_mask for sample in sequence]),
                            visible_mask=np.stack([sample.visible_mask for sample in sequence]),
                            occlusion_mask=np.stack([sample.occlusion_mask for sample in sequence]))
        ground_truth = [{"frame_id": s.frame_id, "timestamp_ms": s.timestamp_ms, "cut": s.cut,
                         "event": s.event, "geometry": None if s.geometry is None else s.geometry.to_dict(),
                         "previous_to_current_h": None if s.motion_h is None else s.motion_h.tolist(),
                         "pixel_sha256": hashlib.sha256(s.image.tobytes()).hexdigest()} for s in sequence]
        (directory / "ground_truth.json").write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
        artifacts[case] = {"input_video": _write_video(directory / "input.mp4", (s.image for s in sequence), fps, codec),
                           "exact_pixels_and_masks": f"{case}/sequence.npz", "labels": f"{case}/ground_truth.json"}
        selected = {0, frames // 3, frames // 2, min(frames - 1, int(frames * .65)), frames - 1}
        for index, sample in enumerate(sequence):
            if index in selected:
                rows_for_sheet.append(_comparison_frame(case, sample, methods, predictions))
    comparison_frames = (_comparison_frame(case, sample, methods, predictions)
                         for case, sequence in sequences.items() for sample in sequence)
    artifacts["comparison"] = _write_video(output / "comparison.mp4", comparison_frames, fps, codec)
    sheet = np.concatenate(rows_for_sheet, axis=0)
    ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise RuntimeError("Contact-sheet encoding failed")
    (output / "contact_sheet.jpg").write_bytes(encoded.tobytes())
    summaries = {method: summarize([r for r in all_rows if r["method"] == method], fps) for method in methods}
    by_case = {case: {method: summarize([r for r in all_rows if r["method"] == method and r["case"] == case], fps)
                      for method in methods} for case in cases}
    report = {
        "schema": "white_line_controlled_synthetic_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "not_real_football_validation": True,
        "settings": {"seed": seed, "cases": list(cases), "frames_per_case": frames, "width": width,
                     "height": height, "fps": fps, "threads": threads, "ema_alpha": ema_alpha,
                     "ema_hold_ms": ema_hold_ms, "include_legacy": include_legacy,
                     "oracle_occlusion_all_methods": oracle_occlusion,
                     "feature_scale": min(height / 192., width / 256.),
                     "initial_line_widths_px": [4 * min(height / 192., width / 256.),
                                               5 * min(height / 192., width / 256.)]},
        "environment": {"python": platform.python_version(), "opencv": cv2.__version__,
                        "numpy": np.__version__, "platform": platform.platform()},
        "assistance": {
            "tracker_initialization": "Both trackers receive exact generator geometry on first frame only; current observation must validate it.",
            "tracker_auto": "No ground-truth motion, cuts, or per-frame geometry; sparse motion and scene-cut heuristics only.",
            "tracker_known_motion": "Exact generator previous-to-current H is supplied when defined; cut frames have no H and no force_cut signal. Diagnostic motion assistance, not independent perception.",
            "occlusion": "Generator pixel occlusion supplied to every method." if oracle_occlusion else "No method receives generator occlusion masks.",
            "visibility": "Every method uses the current-frame LocalLineObserver heuristic; its cost is included. Trackers additionally gate visible output on an accepted current local observation and mark missing support unknown. This is not native legacy/fixed/EMA semantic visibility.",
        },
        "metric_definitions": {
            "empty_masks": "IoU=1 if both masks empty; IoU=0 if exactly one empty. Also report target/nonempty-GT means and micro IoU.",
            "missing": "Present ideal geometry and no predicted band. Missing centre error is image diagonal; missing width error uses GT width (zero-width prediction).",
            "conditional_errors": "Only matched geometries; always read alongside missing count and penalized means. Nearly perpendicular lines have diagonal centre penalty.",
            "jitter": "Exact GT motion transports previous prediction into current coordinates. Signed mean error-change std emphasizes translation. Residual-change RMS first measures all 16 along-line residual changes per pair, then RMS-aggregates pairs, so rotation cannot cancel. Eligible/valid pairs disclosed; cuts excluded and lost pairs not assigned zero jitter.",
            "cut_residue": "Consecutive predicted-geometry frames from cut into target-absent shot until first empty result; separate absent-frame false positives remain counted.",
            "timing": "One independent sequential replay per method; no warmup. Includes detection/geometry/current visibility, excludes construction/generation/scoring/render/IO. First-frame initialization included; P99 on this small sample is descriptive only.",
        },
        "limitations": [
            "Controlled rendered textures, paint, motion and occluders are not independently collected football footage.",
            "Exact initialization, ideal motion and optional oracle occlusion are disclosed assistance, not learned or measured perception quality.",
            "Only one target; no true identity ambiguity, rolling shutter, realistic lens distortion, or full broadcast appearance diversity.",
            "Fixed versus tracker changes local fitting, initialization, gating and temporal processing together; it does not isolate the causal benefit of motion compensation alone.",
            "Foreground masks and exact binary paint labels do not establish compositing-alpha accuracy.",
            "The evaluated pixels are sequence.npz frames. input.mp4 is a lossy playback convenience; rerunning its decoded pixels is a different input.",
            "No conclusions about production stability, 1080p throughput, NVIDIA performance, or real-football generalization are supported.",
        ],
        "summary": summaries, "by_case": by_case, "artifacts": artifacts, "source_sha256": _source_hashes(),
    }
    with (output / "frames.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    metric_rows = []
    for case in ("all", *cases):
        source = summaries if case == "all" else by_case[case]
        for method, summary in source.items():
            row = {"case": case, "method": method}
            row.update({key: value for key, value in summary.items() if not isinstance(value, (dict, list))})
            row.update({"latency_" + key + "_ms": value for key, value in summary["latency_ms"].items()})
            metric_rows.append(row)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[2] / "outputs" / "synthetic"))
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--include-legacy", action="store_true")
    parser.add_argument("--oracle-occlusion", action="store_true")
    parser.add_argument("--ema-alpha", type=float, default=.3)
    parser.add_argument("--ema-hold-ms", type=float, default=160.)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--codec", default="mp4v")
    args = parser.parse_args(argv)
    report = evaluate_synthetic(args.output, frames=args.frames, width=args.width, height=args.height,
                                fps=args.fps, seed=args.seed, cases=args.cases,
                                include_legacy=args.include_legacy, oracle_occlusion=args.oracle_occlusion,
                                ema_alpha=args.ema_alpha, ema_hold_ms=args.ema_hold_ms,
                                threads=args.threads, codec=args.codec)
    print(json.dumps({"output": str(Path(args.output).resolve()), "summary": report["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
