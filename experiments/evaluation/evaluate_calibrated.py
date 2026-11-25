"""Auditable full-frame -> projected target ROI -> visible-pixel replay.

Public calibration examples have no target pixel labels. This runner therefore
reports masks, statuses and separate timings, never detector-derived accuracy.
The optional frozen v3 comparison cold-starts each identical ROI without a
projection prior; it is an integration diagnostic, not a temporal benchmark.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGION_COLORS = ((30, 220, 255), (255, 180, 40), (180, 80, 255))


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_image(path, flags=cv2.IMREAD_COLOR):
    result = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
    if result is None:
        raise ValueError(f"Cannot decode image: {path}")
    return result


def _write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


def load_manifest(path):
    """Load local paths and validate geometry without silently rescaling it.

    image_size is [width, height]. Coordinates are centred, metre-based pitch
    coordinates: x along the 105 m length, y along the 68 m width, z=0.
    Independent photographs must have distinct scene_id values; temporal input
    must preserve acquisition order and timestamps within its scene.
    """
    path = Path(path).resolve()
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload.get("schema_version") == "calibrated-roi-v1":
        from experiments.data.calibrated_data import load_calibrated_manifest
        payload = load_calibrated_manifest(path)
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("manifest.frames must be a nonempty list")
    loaded, last_by_scene = [], {}
    for index, source in enumerate(frames):
        if not isinstance(source, dict):
            raise ValueError(f"frames[{index}] must be an object")
        row = source.copy()
        for required in ("image_path", "image_size", "scene_id", "frame_id", "timestamp_ms"):
            if required not in row:
                raise ValueError(f"frames[{index}] requires {required}")
        relative = Path(row["image_path"])
        if relative.is_absolute():
            raise ValueError("image_path must be relative to the manifest")
        row["resolved_image_path"] = (path.parent / relative).resolve()
        if not row["resolved_image_path"].is_file():
            raise FileNotFoundError(row["resolved_image_path"])
        size = np.asarray(row["image_size"], dtype=float)
        if (size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0)
                or np.any(size != np.rint(size))):
            raise ValueError("image_size must be [width, height] with positive integers")
        if isinstance(row["frame_id"], bool) or not isinstance(row["frame_id"], int):
            raise ValueError("frame_id must be an integer")
        timestamp = row["timestamp_ms"]
        if isinstance(timestamp, bool) or not isinstance(timestamp, (float, int)) or not math.isfinite(timestamp):
            raise ValueError("timestamp_ms must be finite")
        if not isinstance(row["scene_id"], str) or not row["scene_id"]:
            raise ValueError("scene_id must be a nonempty string")
        scene = row["scene_id"]
        if scene in last_by_scene and not row.get("force_cut", False):
            last_id, last_ms = last_by_scene[scene]
            if row["frame_id"] <= last_id or timestamp <= last_ms:
                raise ValueError("frame_id and timestamp_ms must increase within each scene")
        last_by_scene[scene] = (row["frame_id"], timestamp)
        if "world_to_image" in row:
            matrix = np.asarray(row["world_to_image"], dtype=float)
            if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
                raise ValueError("world_to_image must be a finite, nonsingular 3x3 matrix")
        elif not ("K" in row and "w2c" in row):
            raise ValueError("Every frame needs world_to_image or both K and w2c")
        expected = row.get("image_sha256")
        actual = _sha256(row["resolved_image_path"])
        if expected is not None and actual.lower() != str(expected).lower():
            raise ValueError(f"Image SHA-256 mismatch: {relative}")
        row["image_sha256"] = actual
        if row.get("occlusion_path"):
            row["resolved_occlusion_path"] = (path.parent / row["occlusion_path"]).resolve()
            if not row["resolved_occlusion_path"].is_file():
                raise FileNotFoundError(row["resolved_occlusion_path"])
        loaded.append(row)
    return payload, loaded


def _project(points, matrix):
    points = np.asarray(points, np.float64)
    hom = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return hom[:, :2] / hom[:, 2:]


def generate_synthetic_manifest(output, *, frames=24, width=1920, height=1080,
                                fps=30., seed=20261026):
    """Known-pose full pitch with distractor markings and supplied occlusion.

    This is a wiring fixture, not realistic pitch appearance or validation of
    an upstream calibrator. No calibration is estimated from these images.
    """
    if frames < 1 or width < 160 or height < 120 or fps <= 0:
        raise ValueError("Synthetic frames/dimensions/fps are invalid")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ref_w, ref_h = 1800, 1200
    texture = cv2.GaussianBlur(rng.normal(0, 9, (ref_h, ref_w)).astype(np.float32), (3, 3), .7)
    stripes = ((np.arange(ref_w) // 95) % 2 * 6).astype(np.float32)[None, :]
    turf = np.stack((35 + texture * .4, 100 + texture + stripes,
                     38 + texture * .5), axis=-1)
    reference = np.clip(turf, 0, 255).astype(np.uint8)
    world_to_reference = np.array([[14., 0., 900.], [0., 14., 600.], [0., 0., 1.]])

    def points(world):
        return np.rint(_project(world, world_to_reference)).astype(np.int32)

    def line(a, b):
        cv2.line(reference, tuple(points([a])[0]), tuple(points([b])[0]), (233, 237, 232), 3, cv2.LINE_AA)

    def polyline(world, closed=False):
        cv2.polylines(reference, [points(world)], closed, (233, 237, 232), 3, cv2.LINE_AA)

    polyline([(-52.5, -34), (52.5, -34), (52.5, 34), (-52.5, 34)], True)
    line((0, -34), (0, 34))
    angles = np.linspace(0, 2 * math.pi, 240)
    polyline(np.column_stack((9.15 * np.cos(angles), 9.15 * np.sin(angles))), True)
    for side in (-1, 1):
        polyline([(side * 52.5, -20.16), (side * 36, -20.16),
                  (side * 36, 20.16), (side * 52.5, 20.16)])
        polyline([(side * 52.5, -9.16), (side * 47, -9.16),
                  (side * 47, 9.16), (side * 52.5, 9.16)])
        arc = np.linspace(-.92, .92, 80)
        polyline(np.column_stack((side * (41.5 - 9.15 * np.cos(arc)), 9.15 * np.sin(arc))))
    # Real absent paint must not be completed merely because projection exists.
    for x, lo, hi in ((0., 2.0, 2.6), (-36., -2.2, -1.6)):
        a, b = points([(x - .23, lo), (x + .23, hi)])
        reference[a[1]:b[1] + 1, a[0]:b[0] + 1] = np.clip(turf[a[1]:b[1] + 1, a[0]:b[0] + 1], 0, 255).astype(np.uint8)
    src = np.float32([[-60, -40], [60, -40], [60, 40], [-60, 40]])
    destination = np.float32([[.17 * width, .10 * height], [.83 * width, .10 * height],
                              [.98 * width, .94 * height], [.02 * width, .94 * height]])
    base = cv2.getPerspectiveTransform(src, destination)
    records = []
    for index in range(frames):
        phase = index / max(1, frames - 1)
        zoom = 1 + .035 * math.sin(phase * math.pi)
        pan_x = .015 * width * math.sin(phase * 1.7 * math.pi)
        pan_y = .008 * height * math.sin(phase * 2 * math.pi)
        image_motion = np.array([[zoom, 0, width * (1 - zoom) / 2 + pan_x],
                                 [0, zoom, height * (1 - zoom) / 2 + pan_y], [0, 0, 1.]])
        world_to_image = image_motion @ base
        image = cv2.warpPerspective(reference, world_to_image @ np.linalg.inv(world_to_reference),
                                    (width, height), flags=cv2.INTER_LINEAR, borderValue=(30, 80, 34))
        occlusion = np.zeros((height, width), np.uint8)
        if frames > 3 and .25 <= phase <= .7:
            centre = _project([(0.25 * math.sin(phase * 9), -4 + phase * 8)], world_to_image)[0]
            cx, cy = np.rint(centre).astype(int)
            half_w, half_h = max(2, int(width * .004)), max(5, int(height * .019))
            cv2.rectangle(image, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), (150, 35, 20), -1)
            cv2.rectangle(occlusion, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), 255, -1)
        image_relative = f"frames/{index:05d}.png"
        occlusion_relative = f"occlusions/{index:05d}.png"
        _write_image(output / image_relative, image)
        _write_image(output / occlusion_relative, occlusion)
        records.append({"image_path": image_relative, "occlusion_path": occlusion_relative,
                        "image_size": [width, height], "scene_id": "synthetic_known_pose",
                        "frame_id": index, "timestamp_ms": index * 1000 / fps,
                        "world_to_image": world_to_image.tolist(),
                        "calibration_source": "analytic synthetic ground-plane homography",
                        "source_url": "local synthetic fixture",
                        "image_sha256": _sha256(output / image_relative)})
    from white_line.integration import DEFAULT_FIELD_SEGMENTS
    manifest = {"schema_version": "calibrated-roi-v1", "dataset": "synthetic calibrated full pitch",
                "purpose": "Integration fixture; not real-football validation and no pixel GT metrics.",
                "world_coordinates": "metres; origin=pitch centre; x=length; y=width; z=0",
                "target_ids": ["center_midline", "left_penalty_front", "right_penalty_front"],
                "segments_world": DEFAULT_FIELD_SEGMENTS,
                "fps": fps, "seed": seed, "frames": records}
    path = output / "manifest.json"
    _write_json(path, manifest)
    return path


def _statistics(values):
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
    values = np.asarray(values, np.float64)
    return {"count": len(values), "mean": float(values.mean()), "p50": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(values.max())}


def _overlay(image, mask, color=(40, 60, 255)):
    output = image.copy()
    selected = mask != 0
    output[selected] = np.rint(output[selected] * .45 + np.asarray(color) * .55).astype(np.uint8)
    return output


def _label(image, text):
    output = cv2.copyMakeBorder(image, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    cv2.putText(output, text, (7, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
    return output


def _difference(old, new):
    result = np.zeros((*new.shape, 3), np.uint8)
    result[(old != 0) & (new != 0)] = (180, 180, 180)
    result[(old == 0) & (new != 0)] = (40, 220, 40)
    result[(old != 0) & (new == 0)] = (220, 40, 220)
    return result


def _panel(image, width, height):
    scale = min(width / image.shape[1], height / image.shape[0])
    # Masks are never interpolated in the comparison sheet.
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                 max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_NEAREST)
    out = np.full((height, width, 3), 22, np.uint8)
    y, x = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    out[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return out


def _source_hashes():
    files = list((PROJECT_ROOT / "white_line").glob("*.py"))
    files += list((PROJECT_ROOT / "core").rglob("*.py")) + list((PROJECT_ROOT / "core").rglob("*.c"))
    files += list((PROJECT_ROOT / "experiments").rglob("*.py"))
    files += list((PROJECT_ROOT / "examples").rglob("*.py"))
    files += list((PROJECT_ROOT / "white_line" / "baselines" / "weak_v3").rglob("*.py"))
    files += [PROJECT_ROOT / "scripts/evaluation/run_calibrated_demo.py",
              PROJECT_ROOT / "white_line" / "baselines" / "weak_v3" / "SNAPSHOT.json"]
    files += list((PROJECT_ROOT / "configs").rglob("*.json"))
    return {path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path) for path in sorted(files)}


def _baseline(image, occlusion):
    from white_line.baselines.weak_v3.tracker import TemporalLineTracker
    tracker = TemporalLineTracker(visibility_mode="soft_spatial")
    started = perf_counter()
    result = tracker.process(image, 0, 0., occlusion_mask=occlusion)
    elapsed = (perf_counter() - started) * 1000
    return result, elapsed


def run_manifest(manifest_path, output, *, baseline=True, segmenter=None, video=True, resize=None):
    payload, frames = load_manifest(manifest_path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if segmenter is None:
        from white_line.calibrated_pipeline import CalibratedWhiteLineSegmenter
        segmenter = CalibratedWhiteLineSegmenter()
    if resize is not None and (len(resize) != 2 or any(not isinstance(value, int) or value <= 0 for value in resize)):
        raise ValueError("resize must be [width, height] with positive integers")
    source_hashes = _source_hashes()
    records, csv_rows, previous_scene = [], [], None
    video_writer, video_size = None, None
    try:
        for sequence_index, source in enumerate(frames):
            decode_start = perf_counter()
            image = _read_image(source["resolved_image_path"])
            if [image.shape[1], image.shape[0]] != list(source["image_size"]):
                raise ValueError("Decoded dimensions disagree with calibrated image_size; rescale calibration explicitly")
            occlusion = None
            if source.get("resolved_occlusion_path"):
                occlusion = _read_image(source["resolved_occlusion_path"], cv2.IMREAD_GRAYSCALE)
                if occlusion.shape != image.shape[:2]:
                    raise ValueError("occlusion_path shape must match the full frame")
            decode_ms = (perf_counter() - decode_start) * 1000
            kwargs = {name: source[name] for name in ("world_to_image", "K", "w2c") if name in source}
            if "segments_world" in source or "segments_world" in payload:
                kwargs["segments_world"] = source.get("segments_world", payload.get("segments_world"))
            kwargs["calibration_confidence"] = source.get("calibration_confidence", 1.)
            resize_started = perf_counter()
            if resize is not None:
                sx, sy = resize[0] / image.shape[1], resize[1] / image.shape[0]
                scale = np.array([[sx, 0., (sx - 1.) / 2.], [0., sy, (sy - 1.) / 2.], [0., 0., 1.]])
                image = cv2.resize(image, tuple(resize), interpolation=cv2.INTER_LINEAR)
                if occlusion is not None:
                    occlusion = cv2.resize(occlusion, tuple(resize), interpolation=cv2.INTER_NEAREST)
                for matrix_name in ("world_to_image", "K"):
                    if matrix_name in kwargs:
                        kwargs[matrix_name] = scale @ np.asarray(kwargs[matrix_name])
            resize_ms = (perf_counter() - resize_started) * 1000 if resize is not None else 0.
            started = perf_counter()
            result = segmenter.process(image, source["frame_id"], source["timestamp_ms"],
                                       scene_id=source["scene_id"], occlusion_mask=occlusion,
                                       force_cut=source.get("force_cut", False), **kwargs)
            pipeline_ms = (perf_counter() - started) * 1000
            composition_started = perf_counter()
            composed = result.compose_full_frame_mask()
            composition_ms = (perf_counter() - composition_started) * 1000
            if (composed.dtype != np.uint8 or composed.shape != image.shape[:2]
                    or not np.all((composed == 0) | (composed == 255))):
                raise ValueError("Composition must return a full-frame uint8 binary mask")
            folder = output / "frames" / f"{sequence_index:05d}"
            _write_image(folder / "input.png", image)
            _write_image(folder / "full_mask.png", composed)
            full_overlay = image.copy()
            record = {key: value for key, value in source.items() if not key.startswith("resolved_")}
            record.update({"sequence_index": sequence_index, "scene_changed": previous_scene != source["scene_id"],
                           "pipeline_wall_ms": pipeline_ms, "decode_ms": decode_ms,
                           "composition_ms": composition_ms, "resize_ms": resize_ms, "timings_ms": result.timings_ms,
                           "diagnostics": result.diagnostics, "regions": [],
                           "artifacts": {"input": f"frames/{sequence_index:05d}/input.png",
                                         "overlay": f"frames/{sequence_index:05d}/overlay.jpg",
                                         "full_mask": f"frames/{sequence_index:05d}/full_mask.png"}})
            record["processed_image_size"] = [image.shape[1], image.shape[0]]
            record["resize_applied"] = resize is not None
            previous_scene = source["scene_id"]
            baseline_frame_ms = 0.
            for region_index, region in enumerate(result.regions):
                item = {"region_id": region.region_id, "status": region.status,
                        "bbox": region.bbox, "projected_endpoints": region.projected_endpoints,
                        "timings_ms": region.timings_ms, "diagnostics": region.diagnostics,
                        "visible_pixels": 0, "artifacts": {}}
                color = REGION_COLORS[region_index % len(REGION_COLORS)]
                if region.bbox is not None:
                    x0, y0, x1, y1 = map(int, region.bbox)
                    crop = image[y0:y1, x0:x1]
                    shape = crop.shape[:2]
                    masks = {"geometry_band": region.geometry_band, "visible_mask": region.visible_mask}
                    for name, mask in masks.items():
                        if mask.dtype != np.uint8 or mask.shape != shape or not np.all((mask == 0) | (mask == 255)):
                            raise ValueError(f"Invalid ROI-local {name} from {region.region_id}")
                    confidence = region.visible_confidence
                    if confidence is None:
                        confidence = np.zeros(shape, np.float32)
                    if confidence.shape != shape or not np.isfinite(confidence).all() or np.any(confidence < 0) or np.any(confidence > 1):
                        raise ValueError("ROI confidence must be finite and in [0,1]")
                    relative = Path("frames") / f"{sequence_index:05d}" / f"region_{region_index}"
                    raw = {"input": crop, **masks,
                           "confidence_u16": np.rint(confidence * 65535).astype(np.uint16)}
                    for name in ("search_band", "target_extent"):
                        value = getattr(region, name, None)
                        if value is not None:
                            raw[name] = value
                    heatmap = cv2.applyColorMap(np.rint(confidence * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
                    panels = [("ROI input", crop), ("Geometry band (not visibility)", _overlay(crop, region.geometry_band, (255, 150, 0))),
                              ("Calibrated visible pixels", _overlay(crop, region.visible_mask)), ("Confidence 0..1", heatmap)]
                    if baseline:
                        old, old_ms = _baseline(crop, None if occlusion is None else occlusion[y0:y1, x0:x1])
                        baseline_frame_ms += old_ms
                        raw["weak_v3_auto_mask"] = old.visible_mask
                        item["weak_v3_auto"] = {"status": old.status, "process_ms": old_ms,
                                                "visible_pixels": int(np.count_nonzero(old.visible_mask))}
                        panels += [("weak-v3 auto / cold ROI", _overlay(crop, old.visible_mask)),
                                   ("Added green / removed magenta", _difference(old.visible_mask, region.visible_mask))]
                    for name, array in raw.items():
                        path = relative / (name + ".png")
                        _write_image(output / path, array)
                        item["artifacts"][name] = path.as_posix()
                    cols = 3 if baseline else 2
                    panel_w, panel_h = 360, 280
                    tiles = [_label(_panel(panel, panel_w, panel_h), label) for label, panel in panels]
                    sheet = np.vstack([np.hstack(tiles[start:start + cols]) for start in range(0, len(tiles), cols)])
                    sheet_path = relative / "comparison.jpg"
                    _write_image(output / sheet_path, sheet)
                    item["artifacts"]["comparison"] = sheet_path.as_posix()
                    item["visible_pixels"] = int(np.count_nonzero(region.visible_mask))
                    item["roi_pixels"] = int(crop.shape[0] * crop.shape[1])
                    full_overlay[y0:y1, x0:x1] = _overlay(full_overlay[y0:y1, x0:x1], region.visible_mask)
                    cv2.rectangle(full_overlay, (x0, y0), (x1 - 1, y1 - 1), color, 1)
                    cv2.putText(full_overlay, str(region.region_id), (x0, max(16, y0 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
                points = region.projected_endpoints
                if points is not None:
                    points = np.asarray(points, np.float64)
                    # Unbounded projections are diagnostic values, not safe draw coordinates.
                    if points.shape == (2, 2) and np.isfinite(points).all() and np.max(np.abs(points)) < 1e6:
                        endpoints = [tuple(np.rint(point).astype(int)) for point in points]
                        cv2.line(full_overlay, endpoints[0], endpoints[1], color, 1, cv2.LINE_AA)
                        for endpoint in endpoints:
                            cv2.circle(full_overlay, endpoint, 4, color, 1, cv2.LINE_AA)
                record["regions"].append(item)
                csv_rows.append({"sequence_index": sequence_index, "scene_id": source["scene_id"],
                                 "frame_id": source["frame_id"], "timestamp_ms": source["timestamp_ms"],
                                 "region_id": region.region_id, "status": region.status,
                                 "roi_pixels": item.get("roi_pixels", 0), "visible_pixels": item["visible_pixels"],
                                 "pipeline_wall_ms": pipeline_ms, "region_total_ms": region.timings_ms.get("total"),
                                 "weak_v3_auto_ms": item.get("weak_v3_auto", {}).get("process_ms")})
            record["weak_v3_auto_total_ms"] = baseline_frame_ms if baseline else None
            _write_image(folder / "overlay.jpg", full_overlay)
            _write_json(folder / "result.json", record)
            if video:
                display = _panel(full_overlay, 1280, 720)
                if video_writer is None:
                    video_size = (display.shape[1], display.shape[0])
                    video_writer = cv2.VideoWriter(str(output / "overview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                   float(payload.get("replay_fps", payload.get("fps", 5.))), video_size)
                    if not video_writer.isOpened():
                        raise RuntimeError("Cannot open overview.mp4 writer")
                video_writer.write(display)
            records.append(record)
    finally:
        if video_writer is not None:
            video_writer.release()
    if source_hashes != _source_hashes():
        raise RuntimeError("Implementation changed during replay; repeat with stable sources")
    statistics = {"pipeline_wall_ms": _statistics([row["pipeline_wall_ms"] for row in records]),
                  "decode_ms": _statistics([row["decode_ms"] for row in records]),
                  "composition_ms": _statistics([row["composition_ms"] for row in records]),
                  "weak_v3_auto_total_ms": _statistics([row["weak_v3_auto_total_ms"] for row in records if baseline]),
                  "statuses": dict(Counter(item["status"] for row in records for item in row["regions"]))}
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": payload.get("dataset", Path(manifest_path).stem),
              "input_manifest_sha256": _sha256(Path(manifest_path)),
              "input_manifest_metadata": {key: value for key, value in payload.items() if key != "frames"},
              "source_sha256": source_hashes, "platform": platform.platform(),
              "opencv_version": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
              "frame_count": len(records), "statistics": statistics,
              "resize": resize,
              "measurement_notes": [
                  "No pixel ground truth; output count, status and difference colors are not accuracy scores.",
                  "pipeline_wall_ms includes shared projection/motion and all three regions; excludes decode, visualization and file I/O.",
                  "Optional full-mask composition allocates one full-frame mask and is measured separately as composition_ms.",
                  "Single-pass timing includes first-frame initialization, not a repeatable production latency benchmark.",
                  "weak-v3 auto is an independent cold-start on each identical ROI, with no geometric prior and no temporal history; initialization is outside process_ms.",
                  "Independent photos have separate scene IDs; their slideshow is not a continuous video stability evaluation.",
                  "ROI arrays preserve processed-image resolution; comparison sheets are nearest-neighbor display previews.",
                  "Optional resize applies OpenCV half-pixel mapping to calibration and is excluded from pipeline time; upsampling is not native 1080p evidence."],
              "frames": records}
    report = _jsonable(report)
    _write_json(output / "report.json", report)
    with (output / "timings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    _render_html(output, report, video)
    return report


def _render_html(output, report, video):
    sections = []
    for frame in report["frames"]:
        title = f'{frame["sequence_index"]:03d} | {frame["scene_id"]} | frame {frame["frame_id"]}'
        regions = []
        for region in frame["regions"]:
            links = " · ".join(f'<a href="{html.escape(value, quote=True)}">{html.escape(name)}</a>'
                               for name, value in region["artifacts"].items())
            figure = (f'<img loading="lazy" src="{html.escape(region["artifacts"]["comparison"], quote=True)}">'
                      if "comparison" in region["artifacts"] else '<p>No crop: target unavailable in this frame.</p>')
            regions.append(f'<article><h3>{html.escape(str(region["region_id"]))}: {html.escape(str(region["status"]))}</h3>'
                           f'<p>bbox={html.escape(str(region["bbox"]))}; visible={region["visible_pixels"]} pixels</p>'
                           f'{figure}<p>{links}</p><details><summary>Diagnostics</summary><pre>'
                           f'{html.escape(json.dumps(_jsonable(region["diagnostics"]), ensure_ascii=False, indent=2))}</pre></details></article>')
        source = frame.get("source_url")
        attribution = (f'<a href="{html.escape(source, quote=True)}">Original dataset source</a>'
                       if isinstance(source, str) and source.startswith(("https://", "http://")) else '')
        sections.append(f'<section id="frame-{frame["sequence_index"]}"><h2>{html.escape(title)}</h2>'
                        f'<p>{frame["pipeline_wall_ms"]:.2f} ms pipeline; {attribution}</p>'
                        f'<p><a href="{html.escape(frame["artifacts"]["input"], quote=True)}">Original full frame</a> · '
                        f'<a href="{html.escape(frame["artifacts"]["full_mask"], quote=True)}">Composed full-frame mask</a></p>'
                        f'<img loading="lazy" src="{html.escape(frame["artifacts"]["overlay"], quote=True)}">'
                        f'{"".join(regions)}</section>')
    video_tag = '<video controls preload="metadata" src="overview.mp4"></video>' if video else ''
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Calibrated target ROI replay</title><style>body{{font:16px system-ui;max-width:1400px;margin:30px auto;padding:0 20px;background:#17191d;color:#eee}}a{{color:#80caff}}img,video{{max-width:100%;height:auto}}article{{margin:20px 0;padding:16px;background:#242830}}section{{border-top:1px solid #888;padding-top:20px;margin-top:30px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}.note{{padding:16px;background:#343324}}</style>
<h1>全图 → 投影目标 ROI → 可见白线像素</h1><p>{html.escape(str(report["dataset"]))} · {report["frame_count"]} frames</p>
<div class="note">投影线和 geometry_band 只表示目标位置；红色叠加表示实际 visible_mask。白线像素没有人工 GT，因此不报告 IoU 或准确率。绿色/品红表示相对 weak-line-v3 自动冷启动结果的增减，不表示正确/错误。若每帧是不同 scene，视频是独立照片浏览；同 scene 连续帧按输入顺序回放，时间来源见下方元数据。</div>
<p><a href="report.json">Full report JSON</a> · <a href="timings.csv">Per-region timing CSV</a></p>
<details><summary>Dataset, calibration and timing provenance</summary><pre>{html.escape(json.dumps(_jsonable(report["input_manifest_metadata"]), ensure_ascii=False, indent=2))}</pre></details>
<pre>{html.escape(json.dumps(report["statistics"], ensure_ascii=False, indent=2))}</pre>{video_tag}{''.join(sections)}</html>'''
    (output / "index.html").write_text(body, encoding="utf-8", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path, help="Full frames plus calibrated world-to-image transforms")
    inputs.add_argument("--synthetic", action="store_true", help="Create a known-pose full-pitch integration sequence")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "calibrated_demo")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument("--resize", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="Resize inputs AND calibration; upsampling is not native-resolution evidence")
    args = parser.parse_args(argv)
    if args.opencv_threads < 1:
        parser.error("--opencv-threads must be positive")
    cv2.setNumThreads(args.opencv_threads)
    manifest = args.manifest
    if args.synthetic:
        manifest = generate_synthetic_manifest(args.output / "synthetic", frames=args.frames,
                                               width=args.width, height=args.height, fps=args.fps)
    report = run_manifest(manifest, args.output, baseline=not args.no_baseline,
                          video=not args.no_video, resize=args.resize)
    print(json.dumps({"report": str(args.output.resolve() / "report.json"),
                      "frame_count": report["frame_count"], "statistics": report["statistics"]}, indent=2))
    return 0
