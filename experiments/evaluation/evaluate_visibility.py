"""Reproducible frozen/soft/spatial-only visibility comparisons.

Only generated sequences have pixel ground truth. Original images, transformed
photographs and optional decoded video never inherit labels from a detector.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import inspect
import json
import math
from pathlib import Path
import platform
import re
from time import perf_counter_ns

import cv2
import numpy as np

from experiments.benchmarks.benchmark import (
    PROJECT_ROOT, _decode_image, _discover_images, _fit_panel, _label,
    _overlay, _resolved_argument, _sha256, _validate_mask, _write_image,
)
from experiments.evaluation.compare import _source_hashes
from experiments.evaluation.evaluate_synthetic import CASES, _write_video, generate_sequence
from experiments.scenes.weak_visibility_scene import generate_weak_sequence
from white_line.observations import LineGeometry


METHODS = ("frozen_stage12", "frozen_soft_v2", "frozen_weak_v3", "new_soft", "new_soft_spatial", "new_robust")
FROZEN_ROOT = PROJECT_ROOT / "white_line" / "baselines" / "stage12"
FROZEN_SOFT_ROOT = PROJECT_ROOT / "white_line" / "baselines" / "soft_v2"
FROZEN_WEAK_ROOT = PROJECT_ROOT / "white_line" / "baselines" / "weak_v3"


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    return value


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read_png(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode cached PNG: {path}")
    return image


def _verify_frozen_snapshot(root=FROZEN_ROOT):
    manifest = json.loads((root / "SNAPSHOT.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["sha256"].items():
        source = (root / relative).resolve()
        if root.resolve() not in source.parents:
            raise ValueError("Frozen snapshot contains a path outside its directory")
        actual = _sha256(source.read_bytes())
        if actual != expected:
            raise ValueError(f"Frozen baseline source changed: {relative}")
    return manifest


def _visibility_source_hashes():
    # _source_hashes includes every current white_line/*.py and legacy/*.py.
    # Explicitly include this experiment's entry points, stress experiment and
    # baseline identity/configuration, which are outside that helper's glob.
    hashes = _source_hashes()
    required = (
        "white_line/soft_visibility.py", "white_line/pixel_temporal.py",
        "white_line/tracker.py", "experiments/evaluation/evaluate_visibility.py",
        "experiments/evaluation/evaluate_synthetic.py", "scripts/evaluation/run_visibility_compare.py",
        "scripts/evaluation/run_visibility_stress.py", "white_line/baselines/stage12/SNAPSHOT.json",
        "white_line/baselines/stage12/config.json",
        "white_line/baselines/soft_v2/SNAPSHOT.json", "white_line/baselines/soft_v2/config.json",
        "experiments/scenes/weak_visibility_scene.py", "scripts/visualization/render_visibility_focus.py",
        "scripts/evaluation/run_weak_holdout.py", "scripts/audits/compare_visibility_runs.py",
    )
    for relative in required:
        hashes[relative] = _sha256((PROJECT_ROOT / relative).read_bytes())
    for path in sorted((PROJECT_ROOT / "configs").rglob("*.json")):
        hashes[path.relative_to(PROJECT_ROOT).as_posix()] = _sha256(path.read_bytes())
    # Hash the actual frozen implementation, not only its manifest, at both
    # ends of the run. This catches any snapshot modification during a replay.
    for root in (FROZEN_ROOT, FROZEN_SOFT_ROOT, FROZEN_WEAK_ROOT):
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in (".py", ".json"):
                hashes[path.relative_to(PROJECT_ROOT).as_posix()] = _sha256(path.read_bytes())
    return hashes


def _make_tracker(method):
    if method == "frozen_stage12":
        from white_line.baselines.stage12.tracker import TemporalLineTracker
        return TemporalLineTracker()
    if method == "frozen_soft_v2":
        from white_line.baselines.soft_v2.tracker import TemporalLineTracker
        return TemporalLineTracker()
    if method == "frozen_weak_v3":
        from white_line.baselines.weak_v3.tracker import TemporalLineTracker
        return TemporalLineTracker()
    from white_line.tracker import TemporalLineTracker
    if method == "new_robust":
        return TemporalLineTracker(visibility_background_mode="robust_weak")
    mode = {"new_soft": "soft", "new_soft_spatial": "soft_spatial"}[method]
    return TemporalLineTracker(visibility_mode=mode)


def _geometry(value, frozen=False):
    if value is None:
        return None
    geometry_class = LineGeometry
    if frozen == "frozen_weak_v3":
        from white_line.baselines.weak_v3.observations import LineGeometry as geometry_class
    elif frozen == "frozen_soft_v2":
        from white_line.baselines.soft_v2.observations import LineGeometry as geometry_class
    elif frozen:
        from white_line.baselines.stage12.observations import LineGeometry as geometry_class
    return geometry_class(value["p0"], value["p1"], value["width0"], value["width1"])


def _statistics(values):
    values = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not len(values):
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {"count": len(values), "mean": float(values.mean()),
            "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)), "max": float(values.max())}


def visibility_metrics(predicted, truth):
    """Pixel metrics with empty/empty left undefined rather than rewarded."""
    if truth is None:
        return {key: None for key in ("visible_tp", "visible_fp", "visible_fn", "gt_visible_pixels",
                                      "visible_iou", "visible_precision", "visible_recall", "missing_visible_output")}
    prediction, expected = predicted != 0, truth != 0
    tp = int(np.count_nonzero(prediction & expected))
    fp = int(np.count_nonzero(prediction & ~expected))
    fn = int(np.count_nonzero(~prediction & expected))
    return {"visible_tp": tp, "visible_fp": fp, "visible_fn": fn,
            "gt_visible_pixels": tp + fn,
            "visible_iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "visible_precision": tp / (tp + fp) if tp + fp else None,
            "visible_recall": tp / (tp + fn) if tp + fn else None,
            "missing_visible_output": bool(tp + fn and not np.any(prediction))}


def along_line_metrics(predicted, geometry, truth=None, geometry_band=None):
    """One-pixel longitudinal bins; true missing paint/occlusion resets gaps.

    With GT a bin is recovered when >=50% of its visible truth pixels are TP.
    Without GT this only describes any output in the diagnostic geometry band;
    a gap may be real missing paint/occlusion, so these are not accuracy scores.
    """
    prefix = "gt_along" if truth is not None else "output_along"
    names = ("support_bins", "covered_bins", "coverage_fraction", "gap_runs", "longest_gap_px")
    result = {prefix + "_" + name: None for name in names}
    if geometry is None:
        return result
    support = truth if truth is not None else geometry_band
    if support is None:
        return result
    yy, xx = np.nonzero(support)
    if not len(xx):
        return result
    geometry = _geometry(geometry) if isinstance(geometry, dict) else geometry
    positions = (np.column_stack((xx, yy)) - geometry.p0) @ geometry.direction
    bins = np.floor(positions + 1e-7).astype(np.int64)
    bins -= bins.min()
    counts = np.bincount(bins)
    hits = np.bincount(bins, weights=(predicted[yy, xx] != 0), minlength=len(counts))
    valid = counts > 0
    covered = valid & (hits >= counts * .5 if truth is not None else hits > 0)
    missing = valid & ~covered
    padded = np.r_[False, missing, False].astype(np.int8)
    starts = np.flatnonzero(np.diff(padded) == 1)
    stops = np.flatnonzero(np.diff(padded) == -1)
    result.update({prefix + "_support_bins": int(valid.sum()),
                   prefix + "_covered_bins": int(covered.sum()),
                   prefix + "_coverage_fraction": float(covered.sum() / valid.sum()),
                   prefix + "_gap_runs": int(len(starts)),
                   prefix + "_longest_gap_px": int(np.max(stops - starts, initial=0))})
    return result


def aligned_mask_change(previous_mask, current_mask, matrix, previous_valid, current_valid,
                        previous_truth=None, current_truth=None):
    """Use known motion and co-visible support, never tracker motion as truth.

    For synthetic data the domain is the intersection of current visible GT and
    warped previous visible GT. For transformed photographs it is the shared
    original-image support, since all occluders are transformed with the image.
    Empty prediction pairs are recorded as missing coverage, not zero change.
    """
    empty = {"aligned_pair_eligible": False, "aligned_domain_pixels": 0,
             "aligned_pair_output_missing": None, "aligned_changed_fraction": None,
             "aligned_xor_over_union": None, "aligned_xor_pixels": None, "aligned_union_pixels": None}
    if matrix is None or previous_mask is None:
        return empty
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        return empty
    size = (current_mask.shape[1], current_mask.shape[0])
    warped = cv2.warpPerspective(previous_mask, matrix, size, flags=cv2.INTER_NEAREST, borderValue=0) != 0
    support = cv2.warpPerspective(previous_valid, matrix, size, flags=cv2.INTER_NEAREST, borderValue=0) != 0
    domain = support & (current_valid != 0)
    if current_truth is not None:
        if previous_truth is None:
            return empty
        warped_truth = cv2.warpPerspective(previous_truth, matrix, size, flags=cv2.INTER_NEAREST, borderValue=0)
        domain &= (current_truth != 0) & (warped_truth != 0)
    domain_pixels = int(np.count_nonzero(domain))
    if not domain_pixels:
        return empty
    left, right = warped & domain, (current_mask != 0) & domain
    missing = not np.any(left) or not np.any(right)
    result = {**empty, "aligned_pair_eligible": True, "aligned_domain_pixels": domain_pixels,
              "aligned_pair_output_missing": bool(missing)}
    if missing:
        return result
    changed, union = int(np.count_nonzero(left != right)), int(np.count_nonzero(left | right))
    result.update({"aligned_changed_fraction": changed / domain_pixels,
                   "aligned_xor_over_union": changed / union,
                   "aligned_xor_pixels": changed, "aligned_union_pixels": union})
    return result


def _cache_frame(output, directory, image, index, timestamp_ms, *, motion_h=None,
                 visible_truth=None, geometry_truth=None, valid_support=None,
                 geometry=None, event="", cut=False, source=None):
    prefix = directory / f"{index:06d}"
    image_path = Path(str(prefix) + ".input.png")
    _write_image(output / image_path, image)
    record = {"frame_id": index, "timestamp_ms": timestamp_ms, "image": image_path.as_posix(),
              "pixel_sha256": _sha256(image.tobytes()), "width": image.shape[1], "height": image.shape[0],
              "motion_h": _jsonable(motion_h), "geometry_truth": _jsonable(geometry),
              "event": event, "cut": bool(cut), "source": source}
    for key, value in (("visible_truth", visible_truth), ("geometry_truth_mask", geometry_truth), ("valid_support", valid_support)):
        record[key] = None
        if value is not None:
            path = Path(str(prefix) + f".{key}.png")
            _write_image(output / path, value)
            record[key] = path.as_posix()
    return record


def _save_dataset(output, dataset):
    path = Path("inputs") / dataset["name"] / "manifest.json"
    _write_json(output / path, dataset)
    dataset["manifest"] = path.as_posix()
    return dataset


def _static_dataset(output, sources):
    frames = []
    for index, source in enumerate(sources):
        image, digest = _decode_image(source)
        frames.append(_cache_frame(output, Path("inputs/static"), image, index, 0.,
                                   event="independent_original_image", source={"path": str(source), "sha256": digest}))
    return _save_dataset(output, {"name": "static", "kind": "original_images", "has_gt": False,
                                  "cold_start_each_frame": True, "fps": None, "frames": frames})


def _synthetic_dataset(output, case, frames, shape, fps, seed):
    # The existing generator materializes one case. Persist it and release all
    # pixel arrays before replay; never hold predictions for several methods.
    sequence = (generate_weak_sequence(frames, shape, fps, seed) if case == "weak_texture"
                else generate_sequence(case, frames, shape, fps, seed))
    records = []
    name = "synthetic/" + case
    for index in range(len(sequence)):
        sample = sequence[index]
        sequence[index] = None
        records.append(_cache_frame(output, Path("inputs") / name, sample.image, sample.frame_id,
                                    sample.timestamp_ms, motion_h=sample.motion_h,
                                    visible_truth=sample.visible_mask, geometry_truth=sample.geometry_mask,
                                    geometry=sample.geometry, event=sample.event, cut=sample.cut))
    del sequence
    return _save_dataset(output, {"name": name, "kind": "synthetic", "has_gt": True,
                                  "cold_start_each_frame": False, "fps": fps, "seed": seed,
                                  "initialization": "Exact generator geometry supplied on first frame only to every method",
                                  "frames": records})


def _derived_dataset(output, source, source_index, frames, fps, seed):
    image, digest = _decode_image(source)
    height, width = image.shape[:2]
    local_seed = (seed + int(digest[:8], 16)) % (2 ** 32)
    rng = np.random.default_rng(local_seed)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", source.stem)[:55]
    name = f"derived/{source_index:02d}_{safe_name}"
    records, previous = [], None
    source_support = np.full(image.shape[:2], 255, np.uint8)
    for index in range(frames):
        t = index / max(1, frames - 1)
        matrix = np.vstack([cv2.getRotationMatrix2D((width / 2, height / 2), 1.5 * math.sin(t * math.pi), 1 + .05 * t), [0, 0, 1.]])
        matrix[0, 2] += .04 * width * t
        matrix[1, 2] += .02 * height * math.sin(t * 2 * math.pi)
        exposure = 1 + .08 * math.sin(t * 2 * math.pi)
        warped = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpPerspective(source_support, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0)
        if index:
            warped = np.clip(warped.astype(np.float32) * exposure + rng.normal(0, 1.0, warped.shape), 0, 255).astype(np.uint8)
        motion = None if previous is None else matrix @ np.linalg.inv(previous)
        record = _cache_frame(output, Path("inputs") / name, warped, index, index * 1000. / fps,
                              motion_h=motion, valid_support=valid, event="controlled_photo_transform",
                              source={"path": str(source), "sha256": digest})
        record.update({"source_to_frame_h": matrix.tolist(), "exposure_gain": exposure,
                       "noise_std_uint8": 1.0 if index else 0.})
        records.append(record)
        previous = matrix
    return _save_dataset(output, {"name": name, "kind": "derived_photo", "has_gt": False,
                                  "cold_start_each_frame": False, "fps": fps, "seed": local_seed,
                                  "description": "Controlled transforms of one still photograph; not independently captured video; no pixel labels",
                                  "frames": records})


def _video_dataset(output, source, frames, start_frame):
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open real video: {source}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Real video has invalid FPS")
        for index in range(start_frame):
            ok, _ = capture.read()
            if not ok:
                raise ValueError(f"Video ended before start frame {start_frame}, at frame {index}")
        records, shape = [], None
        for index in range(frames):
            ok, image = capture.read()
            if not ok:
                break
            if shape is not None and image.shape != shape:
                raise ValueError("Video frame dimensions changed")
            shape = image.shape
            record = _cache_frame(output, Path("inputs/video"), image, index,
                                  (start_frame + index) * 1000. / fps, event="decoded_real_video")
            record["source_frame_id"] = start_frame + index
            records.append(record)
        if not records:
            raise ValueError("No real-video frames decoded")
    finally:
        capture.release()
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return _save_dataset(output, {"name": "video", "kind": "real_video", "has_gt": False,
                                  "cold_start_each_frame": False, "fps": fps,
                                  "source": {"path": str(source), "sha256": digest.hexdigest()},
                                  "timestamp_note": "Nominal FPS timestamps; all consecutive decoded frames retained",
                                  "frames": records})


def _visible_overlay(image, mask, band):
    result = _overlay(image, mask)
    contours, _ = cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result, contours, -1, (255, 255, 0), 1)
    return result


def _timing_stages(result):
    stages = dict(getattr(result, "timings_ms", {}) or {})
    for name, value in stages.items():
        if not isinstance(name, str) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value) or value < 0:
            raise ValueError("Tracker stage timings must be finite nonnegative numbers")
    return {name: float(value) for name, value in stages.items()}


def _replay_dataset(output, dataset, method, seed, known_motion=False, save_confidence=False):
    run_name = dataset["name"] + ("/known_motion" if known_motion else "/auto")
    directory = Path("runs") / run_name / method
    (output / directory).mkdir(parents=True)
    cv2.setRNGSeed(seed % (2 ** 31 - 1))
    tracker = None if dataset["cold_start_each_frame"] else _make_tracker(method)
    rows, records = [], []
    previous_mask = previous_valid = previous_truth = previous_geometry = None
    with (output / directory / "frames.jsonl").open("w", encoding="utf-8") as stream:
        for index, frame in enumerate(dataset["frames"]):
            image = _read_png(output / frame["image"])
            truth = _read_png(output / frame["visible_truth"]) if frame["visible_truth"] else None
            valid = (_read_png(output / frame["valid_support"]) if frame["valid_support"]
                     else np.full(image.shape[:2], 255, np.uint8))
            if dataset["cold_start_each_frame"]:
                cv2.setRNGSeed(seed % (2 ** 31 - 1))
                tracker = _make_tracker(method)
            initial = (_geometry(frame["geometry_truth"], method if method.startswith("frozen_") else False)
                       if dataset["has_gt"] and index == 0 else None)
            kwargs = {"initial_geometry": initial}
            if known_motion and frame["motion_h"] is not None:
                kwargs["motion_h"] = np.asarray(frame["motion_h"], np.float64)
            # No ground-truth cut, occlusion or per-frame geometry enters process().
            started = perf_counter_ns()
            result = tracker.process(image, frame["frame_id"], frame["timestamp_ms"], **kwargs)
            elapsed = (perf_counter_ns() - started) / 1e6
            mask, band = result.visible_mask, result.geometry_band
            _validate_mask(mask, image, f"{run_name}/{method}/{index} visible")
            _validate_mask(band, image, f"{run_name}/{method}/{index} band")
            stages = _timing_stages(result)
            confidence = getattr(result, "visible_confidence", None)
            if confidence is not None and (not isinstance(confidence, np.ndarray)
                    or confidence.dtype != np.float32 or confidence.shape != mask.shape
                    or not np.isfinite(confidence).all() or confidence.min() < 0 or confidence.max() > 1):
                raise ValueError("visible_confidence must be finite float32 HxW in [0,1]")
            prefix = (directory / f"{index:06d}").as_posix()
            paths = {"visible_mask": prefix + ".visible.png", "geometry_band": prefix + ".geometry.png",
                     "overlay": prefix + ".overlay.png"}
            _write_image(output / paths["visible_mask"], mask)
            _write_image(output / paths["geometry_band"], band)
            _write_image(output / paths["overlay"], _visible_overlay(image, mask, band))
            if confidence is not None:
                paths["confidence_u16"] = prefix + ".confidence16.png"
                _write_image(output / paths["confidence_u16"], np.rint(confidence * 65535).astype(np.uint16))
                if save_confidence:
                    paths["confidence_float32"] = prefix + ".confidence.npy"
                    np.save(output / paths["confidence_float32"], confidence, allow_pickle=False)
            change = aligned_mask_change(previous_mask, mask, frame["motion_h"] if not frame["cut"] else None,
                                         previous_valid, valid, previous_truth, truth)
            geometry = _jsonable(result.geometry)
            center_change = width_change = None
            if geometry is not None and previous_geometry is not None and frame["motion_h"] is not None and not frame["cut"]:
                transported = _geometry(previous_geometry).transformed(frame["motion_h"])
                current = _geometry(geometry)
                center_change = float(abs((current.midpoint - transported.midpoint) @ current.normal))
                width_change = float(abs(current.width - transported.width))
            motion = dict(getattr(result, "motion", {}) or {})
            pixels = int(np.count_nonzero(mask))
            outside = int(np.count_nonzero((mask != 0) & (band == 0)))
            row = {"run": run_name, "kind": dataset["kind"], "method": method, "frame_id": frame["frame_id"],
                   "timestamp_ms": frame["timestamp_ms"], "has_gt": dataset["has_gt"], "event": frame["event"],
                   "latency_ms": elapsed, "status": result.status, "measured": bool(result.measured),
                   "visibility_status": getattr(result, "visibility_status", "unknown"),
                   "output_visible_pixels": pixels, "output_visible_fraction": pixels / mask.size,
                   "output_nonempty": bool(pixels), "geometry_present": geometry is not None,
                   "visible_outside_geometry_pixels": outside, "visible_outside_geometry_fraction": outside / pixels if pixels else None,
                   "motion_valid": motion.get("valid"), "motion_reason": motion.get("reason"),
                   "observation_reason": getattr(result, "reason", ""), "reset_reason": getattr(result, "reset_reason", ""),
                   "geometry_center_change_after_known_motion_px": center_change,
                   "geometry_width_change_after_known_motion_px": width_change,
                   **visibility_metrics(mask, truth), **change,
                   **along_line_metrics(mask, frame["geometry_truth"] if truth is not None else geometry,
                                        truth=truth, geometry_band=band),
                   **{"stage_" + name + "_ms": value for name, value in stages.items()}}
            record = {**row, "geometry": geometry, "motion": _jsonable(motion), "timings_ms": stages,
                      "visibility_diagnostics": _jsonable(getattr(result, "visibility_diagnostics", {}) or {}),
                      "source_pixel_sha256": frame["pixel_sha256"], "paths": paths}
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            rows.append(row)
            records.append(record)
            previous_mask, previous_valid = mask.copy(), valid
            previous_truth, previous_geometry = truth, geometry
    metadata = {"class": type(tracker).__module__ + "." + type(tracker).__qualname__,
                "constructor_defaults": {name: _jsonable(item.default) for name, item in inspect.signature(type(tracker)).parameters.items()
                                         if item.default is not inspect.Parameter.empty},
                "requested_visibility_mode": {"frozen_stage12": "frozen_hard", "frozen_soft_v2": "frozen_soft_v2", "frozen_weak_v3": "frozen_weak_v3", "new_soft": "soft", "new_soft_spatial": "soft_spatial", "new_robust": "soft"}[method],
                "requested_background_mode": "robust_weak" if method == "new_robust" else ("v3" if method.startswith("new_") else "frozen"),
                "frames_jsonl": (directory / "frames.jsonl").as_posix()}
    return rows, records, metadata


def _summarize(rows, fps):
    count = len(rows)
    gt_rows = [row for row in rows if row["has_gt"]]
    positives = [row for row in gt_rows if row["gt_visible_pixels"] > 0]
    absent = [row for row in gt_rows if row["gt_visible_pixels"] == 0]
    tp, fp, fn = (sum(row[key] for row in gt_rows) for key in ("visible_tp", "visible_fp", "visible_fn"))
    eligible = [row for row in rows if row["aligned_pair_eligible"]]
    stage_names = sorted({key for row in rows for key in row if key.startswith("stage_")})
    result = {
        "frames": count, "latency_ms": _statistics([row["latency_ms"] for row in rows]),
        "deadline_violations": sum(row["latency_ms"] > 1000. / fps for row in rows) if fps else None,
        "output_nonempty_frames": sum(row["output_nonempty"] for row in rows),
        "output_frame_coverage": sum(row["output_nonempty"] for row in rows) / count,
        "output_pixel_fraction": _statistics([row["output_visible_fraction"] for row in rows]),
        "visible_outside_geometry_pixels": sum(row["visible_outside_geometry_pixels"] for row in rows),
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "visibility_status_counts": dict(Counter(row["visibility_status"] for row in rows)),
        "aligned_eligible_pairs": len(eligible),
        "aligned_pairs_with_missing_output": sum(bool(row["aligned_pair_output_missing"]) for row in eligible),
        "aligned_scored_pairs": sum(row["aligned_changed_fraction"] is not None for row in rows),
        "aligned_changed_fraction": _statistics([row["aligned_changed_fraction"] for row in rows]),
        "aligned_xor_over_union": _statistics([row["aligned_xor_over_union"] for row in rows]),
        "geometry_center_change_after_known_motion_px": _statistics([row["geometry_center_change_after_known_motion_px"] for row in rows]),
        "geometry_width_change_after_known_motion_px": _statistics([row["geometry_width_change_after_known_motion_px"] for row in rows]),
        "stages_ms": {name: _statistics([row.get(name) for row in rows]) for name in stage_names},
        "synthetic_gt_metrics": None,
        "along_line": {key: _statistics([row.get(key) for row in rows]) for key in
                       ("gt_along_coverage_fraction", "gt_along_gap_runs", "gt_along_longest_gap_px",
                        "output_along_coverage_fraction", "output_along_gap_runs", "output_along_longest_gap_px")},
    }
    if gt_rows:
        result["synthetic_gt_metrics"] = {
            "visible_tp": tp, "visible_fp": fp, "visible_fn": fn,
            "visible_micro_iou": tp / (tp + fp + fn) if tp + fp + fn else None,
            "visible_micro_precision": tp / (tp + fp) if tp + fp else None,
            "visible_micro_recall": tp / (tp + fn) if tp + fn else None,
            "visible_iou_on_nonempty_gt": _statistics([row["visible_iou"] for row in positives]),
            "gt_visible_frames": len(positives), "missing_output_on_gt_visible_frames": sum(row["missing_visible_output"] for row in positives),
            "gt_empty_frames": len(absent), "false_positive_frames_on_empty_gt": sum(row["output_nonempty"] for row in absent),
            "false_positive_pixels_on_empty_gt": sum(row["visible_fp"] for row in absent),
        }
    return result


def _geometry_control(output, records):
    comparisons = {}
    baseline = records["frozen_stage12"]
    for method in METHODS[1:]:
        rows = []
        for reference, candidate in zip(baseline, records[method]):
            left, right = _geometry(reference["geometry"]), _geometry(candidate["geometry"])
            presence_mismatch = (left is None) != (right is None)
            delta = None
            if left is not None and right is not None:
                right = right.aligned_to(left)
                delta = float(np.max(np.abs(np.r_[left.p0 - right.p0, left.p1 - right.p1,
                                                  left.width0 - right.width0, left.width1 - right.width1])))
            left_mask = _read_png(output / reference["paths"]["geometry_band"])
            right_mask = _read_png(output / candidate["paths"]["geometry_band"])
            changed = int(np.count_nonzero(left_mask != right_mask))
            rows.append({"frame_id": reference["frame_id"], "geometry_presence_mismatch": presence_mismatch,
                         "geometry_max_absolute_delta_px": delta, "geometry_band_changed_pixels": changed})
        comparisons[method] = {"geometry_presence_mismatch_frames": sum(row["geometry_presence_mismatch"] for row in rows),
                               "geometry_band_changed_pixels": sum(row["geometry_band_changed_pixels"] for row in rows),
                               "max_geometry_delta_px": max((row["geometry_max_absolute_delta_px"] or 0 for row in rows), default=0.),
                               "all_geometry_identical": all(not row["geometry_presence_mismatch"] and not row["geometry_band_changed_pixels"]
                                                              and (row["geometry_max_absolute_delta_px"] or 0) <= 1e-9 for row in rows),
                               "frames": rows}
    return comparisons


def _panel(image, title, detail, width=320, height=220):
    canvas = np.full((height + 48, width, 3), 255, np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    _label(canvas, title, (7, 18), width - 14, .45)
    _label(canvas, detail, (7, 37), width - 14, .40)
    canvas[48:] = _fit_panel(image, width, height)
    return canvas


def _comparison_frame(output, dataset, records, index):
    source = dataset["frames"][index]
    original = _read_png(output / source["image"])
    top = [_panel(original, dataset["name"], f"frame {source['frame_id']} | original")]
    truth = (_read_png(output / source["visible_truth"]) if source["visible_truth"] else np.zeros(original.shape[:2], np.uint8))
    bottom = [_panel(truth, "Visible ground truth" if dataset["has_gt"] else "NO PIXEL GROUND TRUTH", "Raw PNG masks are authoritative; MP4 is a preview")]
    masks = {}
    for method in ("frozen_weak_v3", "new_soft", "new_robust"):
        record = records[method][index]
        overlay = _read_png(output / record["paths"]["overlay"])
        masks[method] = _read_png(output / record["paths"]["visible_mask"])
        top.append(_panel(overlay, method, f"{record['status']} | {record['latency_ms']:.2f} ms"))
    added = (masks["new_robust"] != 0) & (masks["frozen_weak_v3"] == 0)
    removed = (masks["new_robust"] == 0) & (masks["frozen_weak_v3"] != 0)
    difference = np.zeros_like(original)
    difference[(masks["new_robust"] != 0) & (masks["frozen_weak_v3"] != 0)] = (180, 180, 180)
    difference[added], difference[removed] = (40, 220, 40), (220, 40, 220)
    for method in ("frozen_stage12", "frozen_soft_v2"):
        record = records[method][index]
        mask = _read_png(output / record["paths"]["visible_mask"])
        bottom.append(_panel(mask, method + " / raw visible", f"{record['output_visible_pixels']} px | outside band {record['visible_outside_geometry_pixels']}"))
    bottom.append(_panel(difference, "Optional robust minus weak-line-v3", f"green +{added.sum()} | magenta -{removed.sum()} | not GT"))
    return np.concatenate([np.concatenate(top, axis=1), np.concatenate(bottom, axis=1)], axis=0)


def _html_report(output, report, previews):
    def link(path, label):
        return f'<a href="{html.escape(path, quote=True)}">{html.escape(label)}</a>'

    lines = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>Visibility comparison</title>',
             '<style>body{font:15px system-ui;margin:24px;color:#17212b}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd3da;padding:8px;vertical-align:top}img{max-width:100%;height:auto}details{margin:18px 0}small{color:#52606d}code{background:#eef2f5}video{max-width:100%}</style>',
             '<h1>白线可见像素对比</h1><p>红色：可见像素预测；青色轮廓：诊断几何线带。soft confidence 是外观置信分数，并非校准概率或合成 alpha。</p>',
             '<p>主对比上排：原图 / 冻结 weak-line-v3 / 当前默认 new_soft / 可选弱线增强 new_robust。默认使用 v3 空间分割并改进时序；new_robust 额外启用 robust_weak 背景估计。下排：GT（如有）/ stage12 / soft-v2 / 可选增强相对 v3 的像素差异（绿=新增、紫=移除、灰=共有，不代表正确与错误）。默认仅空间版本 new_soft_spatial 及全部方法的原始 mask、逐帧数据均保留。</p>',
             '<p>原始图片、静态图片派生序列和实拍视频没有像素 GT，不报告准确率。受控 synthetic 标签只评价该生成场景。空输出不计为零抖动；必须同时阅读覆盖率、漏输出与假阳性。</p>',
             '<p>沿线指标：有 GT 时每 1 像素纵向截面至少恢复 50% 真白线才算覆盖，真实缺损和遮挡会切断漏检段；无 GT 时只描述几何走廊中是否有输出，缺口可能是真实缺损，不能当作准确度。</p>',
             '<p>' + link('report.json', '完整 JSON 报告') + ' · ' + link('frames.csv', '逐帧 CSV') + '</p>',
             '<table><tr><th>序列 / 方法</th><th>耗时 P50 / P95 / P99 ms</th><th>输出覆盖</th><th>可评分/有效时序对</th><th>运动对齐 XOR / union 均值</th><th>仅 synthetic 的微 IoU / P / R</th><th>沿线覆盖 / 最长缺口均值 px</th></tr>']
    for run_name, run in report["runs"].items():
        for method, summary in run["summary"].items():
            latency = summary["latency_ms"]
            gt = summary["synthetic_gt_metrics"]
            quality = "无像素 GT" if gt is None else " / ".join("—" if gt[key] is None else f"{gt[key]:.3f}" for key in
                                                                  ("visible_micro_iou", "visible_micro_precision", "visible_micro_recall"))
            prefix = "output_along" if gt is None else "gt_along"
            coverage = summary["along_line"][prefix + "_coverage_fraction"]["mean"]
            gap = summary["along_line"][prefix + "_longest_gap_px"]["mean"]
            along = "—" if coverage is None else f'{coverage:.1%} / {gap:.1f}'
            if gt is None:
                along += "（输出描述）"
            jitter = summary["aligned_xor_over_union"]["mean"]
            jitter_text = "—" if jitter is None else f"{jitter:.4f}"
            lines.append(f'<tr><td>{html.escape(run_name)}<br>{method}</td><td>{latency["p50"]:.2f} / {latency["p95"]:.2f} / {latency["p99"]:.2f}</td>'
                         f'<td>{summary["output_nonempty_frames"]}/{summary["frames"]}</td><td>{summary["aligned_scored_pairs"]}/{summary["aligned_eligible_pairs"]}; '
                         f'缺输出 {summary["aligned_pairs_with_missing_output"]}</td><td>{jitter_text}</td><td>{quality}</td><td>{along}</td></tr>')
    lines.append('</table>')
    for preview in previews:
        lines.append(f'<details open><summary>{html.escape(preview["title"])}</summary>')
        if preview.get("video"):
            lines.append(f'<video controls preload="metadata" src="{html.escape(preview["video"], quote=True)}"></video>')
        for frame in preview["frames"]:
            lines.append(f'<p>{html.escape(frame["label"])}</p><img loading="lazy" src="{html.escape(frame["comparison"], quote=True)}">')
            lines.append('<p>' + link(frame["original"], '原图 raw PNG') + ' · ' + ' · '.join(
                link(paths["visible_mask"], name + ' mask PNG') + ' / ' + link(paths["overlay"], 'overlay')
                + (' / ' + link(paths["confidence_u16"], 'confidence 16bit') if paths.get("confidence_u16") else '')
                for name, paths in frame["methods"].items()) + '</p>')
        lines.append('</details>')
    lines.append('</html>')
    (output / "index.html").write_text("\n".join(lines), encoding="utf-8")


def evaluate_visibility(output_path, *, input_path=None, suites=("static", "synthetic", "derived"),
                        cases=CASES, frames=8, width=256, height=192, fps=30., seed=20261024,
                        known_motion_diagnostic=False, make_video=True, codec="mp4v",
                        save_confidence=False, video=None, video_start=0):
    if not suites or any(suite not in ("static", "synthetic", "derived", "weak") for suite in suites) or len(set(suites)) != len(suites):
        raise ValueError("suites must be a nonempty unique selection of static/synthetic/derived/weak")
    if not cases or any(case not in CASES for case in cases) or len(set(cases)) != len(cases):
        raise ValueError("cases must be a nonempty unique subset of the existing synthetic cases")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 8:
        raise ValueError("frames must be an integer >= 8")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 64 for value in (width, height)):
        raise ValueError("synthetic width/height must be integers >= 64")
    if not math.isfinite(fps) or fps <= 0 or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("fps must be finite and positive; seed must be a nonnegative integer")
    if not isinstance(video_start, int) or isinstance(video_start, bool) or video_start < 0:
        raise ValueError("video_start must be a nonnegative integer")
    if len(codec) != 4 or not codec.isascii():
        raise ValueError("codec must have four ASCII characters")
    output = Path(output_path).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output must be a new or empty directory: {output}")
    input_path = Path(input_path).resolve() if input_path is not None else PROJECT_ROOT / "data/samples/jpeg"
    sources = _discover_images(input_path, output)[0] if "static" in suites or "derived" in suites else []
    if video is not None:
        video = Path(video).resolve()
        if not video.is_file():
            raise FileNotFoundError(video)
        if output == video or output in video.parents:
            raise ValueError("Output directory must not contain the video input")
    frozen = _verify_frozen_snapshot()
    frozen_soft = _verify_frozen_snapshot(FROZEN_SOFT_ROOT)
    frozen_weak = _verify_frozen_snapshot(FROZEN_WEAK_ROOT)
    initial_hashes = _visibility_source_hashes()
    output.mkdir(parents=True, exist_ok=True)
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    report = {"schema": "white_line_visibility_comparison_v3", "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "settings": {"suites": list(suites), "cases": list(cases), "frames": frames, "width": width, "height": height,
                           "fps": fps, "seed": seed, "opencv_threads": 1, "method_order": list(METHODS),
                           "known_motion_diagnostic": known_motion_diagnostic, "save_float32_confidence": save_confidence},
              "frozen_baseline": frozen, "frozen_soft_v2_baseline": frozen_soft,
              "frozen_weak_v3_baseline": frozen_weak, "runs": {}, "datasets": {},
              "environment": {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__,
                              "platform": platform.platform()},
              "metric_definitions": {
                  "ground_truth": "Only synthetic/weak generator visible masks are pixel ground truth; never detector output.",
                  "along_line": "One-pixel longitudinal bins projected onto truth geometry when labeled, otherwise diagnostic estimated geometry. GT bin recovered if >=50% of its visible pixels are true positives; absent GT bins reset missing-run lengths so real paint holes/occlusion are not counted as errors. No-GT output bin covered if any prediction lies inside geometry band; its coverage/gaps are descriptions, never accuracy. Missing geometry/support yields null.",
                  "empty_masks": "Empty/empty IoU and undefined precision/recall are null. Missing outputs and false-positive pixels/frames reported explicitly.",
                  "temporal_domain": "Valid known previous-to-current H, no cut. Synthetic: current GT visible intersect warped previous GT visible and common image support. Derived stills: common transformed original-image support; no pixel labels. Real video: no GT motion, so aligned change is not scored.",
                  "temporal_scores": "XOR/domain fraction and XOR/foreground-union, conditional on both predictions nonempty in domain. Empty prediction pairs excluded from change averages and counted as missing output; eligible/scored counts disclosed.",
                  "geometry_control": "Geometry estimation is intended to be unchanged. Independent replay compares frozen/new geometry and raw bands frame by frame; any mismatch is disclosed rather than assumed zero.",
                  "timing": "Only tracker.process wall time, including visibility; excludes construction, input decode, scoring, validation, overlays, encoding and file writes. Independent sequential method replays; single OpenCV thread; first frames retained. Small-sample P99 is descriptive.",
                  "static_timing": "One cold-start process call per original image and method, no warmup or repeats. The default seven-image timing distribution describes this small image set, not steady-state latency.",
                  "stage_timing": "Tracker-provided stage values are preserved. The total stage includes its children and must not be added to them.",
                  "confidence": "16-bit PNG stores rounded confidence*65535; optional .npy retains float32. Appearance confidence is neither calibrated probability nor compositing alpha.",
              },
              "assistance": {"static_and_derived": "Each original image cold starts independently, no line hint or GT. Derived sequences start without a hint.",
                             "synthetic_auto": "Same exact generator geometry given to every method on first frame only. No motion, occlusion or cut oracle is supplied.",
                             "known_motion_diagnostic": "Optional separate replay receives exact generator H when valid; still no cut/occlusion oracle. This is additional assistance, not the primary comparison."},
              "limitations": ["Transformed photographs are controlled derivatives, not independent real footage.",
                              "Synthetic pixel metrics support only the generated scenes, not real-football accuracy or alpha quality.",
                              "Low temporal change is insufficient without coverage, recall and false-positive diagnostics.",
                              "One target per tracker; the benchmark does not establish multi-target production throughput.",
                              "One synthetic case is materialized by the existing generator at a time, then released before replay; large cases still require generator memory.",
                              "Lossless PNG inputs/masks are evidence; encoded videos are lossy previews."]}
    all_rows, previews = [], []

    def execute(dataset):
        report["datasets"][dataset["name"]] = {key: value for key, value in dataset.items() if key != "frames"}
        report["datasets"][dataset["name"]]["frame_count"] = len(dataset["frames"])
        modes = (False, True) if dataset["has_gt"] and known_motion_diagnostic else (False,)
        for known in modes:
            run_name = dataset["name"] + ("/known_motion" if known else "/auto")
            records, summaries, metadata = {}, {}, {}
            for method in METHODS:
                print(f"visibility {run_name}: {method} ({len(dataset['frames'])} frames)", flush=True)
                rows, records[method], metadata[method] = _replay_dataset(output, dataset, method, seed, known, save_confidence)
                all_rows.extend(rows)
                summaries[method] = _summarize(rows, dataset["fps"])
            geometry = _geometry_control(output, records)
            run = {"summary": summaries, "methods": metadata, "geometry_control": geometry}
            preview = {"title": run_name, "frames": []}
            run_directory = Path("previews") / run_name
            (output / run_directory).mkdir(parents=True, exist_ok=True)
            selected = range(len(dataset["frames"])) if dataset["cold_start_each_frame"] else sorted({0, len(dataset["frames"]) // 2, len(dataset["frames"]) - 1})
            for index in selected:
                path = run_directory / f"{index:06d}.comparison.png"
                _write_image(output / path, _comparison_frame(output, dataset, records, index))
                frame = dataset["frames"][index]
                preview["frames"].append({"label": frame["source"]["path"] if frame.get("source") else f"frame {frame['frame_id']}: {frame['event']}",
                                           "comparison": path.as_posix(), "original": frame["image"],
                                           "methods": {method: records[method][index]["paths"] for method in METHODS}})
            if make_video and not dataset["cold_start_each_frame"]:
                video_path = run_directory / "comparison.mp4"
                run["comparison_video"] = _write_video(output / video_path,
                    (_comparison_frame(output, dataset, records, index) for index in range(len(dataset["frames"]))), dataset["fps"], codec)
                preview["video"] = video_path.as_posix()
            report["runs"][run_name] = run
            previews.append(preview)
            # Checkpoint completed cases without retaining their full-resolution arrays.
            _write_json(output / "report.partial.json", report)

    try:
        if "static" in suites:
            execute(_static_dataset(output, sources))
        if "synthetic" in suites:
            for case in cases:
                execute(_synthetic_dataset(output, case, frames, (height, width), fps, seed))
        if "weak" in suites:
            execute(_synthetic_dataset(output, "weak_texture", frames, (height, width), fps, seed))
        if "derived" in suites:
            for index, source in enumerate(sources):
                execute(_derived_dataset(output, source, index, frames, fps, seed))
        if video is not None:
            execute(_video_dataset(output, video, frames, video_start))
    finally:
        cv2.setNumThreads(previous_threads)
    fields = list(dict.fromkeys(key for row in all_rows for key in row))
    with (output / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    final_hashes = _visibility_source_hashes()
    if initial_hashes != final_hashes:
        changed = sorted(key for key in initial_hashes.keys() | final_hashes.keys()
                         if initial_hashes.get(key) != final_hashes.get(key))
        raise RuntimeError("Source changed during evaluation; partial results must not be used: " + ", ".join(changed))
    _verify_frozen_snapshot()
    _verify_frozen_snapshot(FROZEN_SOFT_ROOT)
    _verify_frozen_snapshot(FROZEN_WEAK_ROOT)
    report["source_sha256"] = initial_hashes
    report["paths"] = {"html": str(output / "index.html"), "report": str(output / "report.json"), "frames_csv": str(output / "frames.csv")}
    _write_json(output / "report.json", report)
    _html_report(output, report, previews)
    print(f"Visibility comparison: {output / 'index.html'}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Original image or directory; default project data/samples/jpeg")
    parser.add_argument("--output", help="New/empty directory; default project outputs/visibility_compare")
    parser.add_argument("--suites", nargs="+", choices=("static", "synthetic", "derived", "weak"), default=["static", "synthetic", "derived"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--width", type=int, default=256, help="Synthetic width; original photographs retain their native dimensions")
    parser.add_argument("--height", type=int, default=192, help="Synthetic height")
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--known-motion-diagnostic", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--save-confidence-arrays", action="store_true", help="Also save exact float32 .npy arrays; uses more disk")
    parser.add_argument("--video", help="Optional real video; no pixel or motion GT is assumed")
    parser.add_argument("--video-start", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        evaluate_visibility(_resolved_argument(args.output, "outputs/visibility_compare"),
                            input_path=_resolved_argument(args.input, "data/samples/jpeg"), suites=args.suites,
                            cases=args.cases, frames=args.frames, width=args.width, height=args.height,
                            fps=args.fps, seed=args.seed, known_motion_diagnostic=args.known_motion_diagnostic,
                            make_video=not args.no_video, codec=args.codec, save_confidence=args.save_confidence_arrays,
                            video=args.video, video_start=args.video_start)
    except (OSError, ValueError, TypeError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0

