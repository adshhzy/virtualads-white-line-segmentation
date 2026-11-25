"""Sequential, single-target video comparison without ground-truth labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from experiments.benchmarks.benchmark import (
    _fit_panel, _label, _latency_summary, _mask_statistics, _overlay,
    _resolved_argument, _validate_mask,
)
from experiments.evaluation.compare import _source_hashes, ensure_output_safety


def validate_roi(roi, shape):
    """Convert CLI xywh to full-frame xyxy-exclusive coordinates without clipping."""
    height, width = shape[:2]
    if roi is None:
        return 0, 0, width, height
    if len(roi) != 4 or any(isinstance(value, bool) or not isinstance(value, int) for value in roi):
        raise ValueError("ROI must be four integers: x y width height")
    x, y, roi_width, roi_height = roi
    if min(x, y) < 0 or min(roi_width, roi_height) <= 0 or x + roi_width > width or y + roi_height > height:
        raise ValueError(f"ROI {roi} is outside frame dimensions {width}x{height}")
    return x, y, x + roi_width, y + roi_height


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


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _initial_geometry(line, width, shape):
    if line is None:
        return None
    from white_line.observations import LineGeometry

    coordinates = np.asarray(line, dtype=np.float64)
    if coordinates.shape != (4,) or not np.isfinite(coordinates).all():
        raise ValueError("initial_line must contain four finite full-frame coordinates")
    points = coordinates.reshape(2, 2)
    if (np.any(points < 0) or np.any(points[:, 0] >= shape[1]) or np.any(points[:, 1] >= shape[0])
            or np.linalg.norm(points[1] - points[0]) <= 1e-6):
        raise ValueError("initial_line endpoints must be distinct and inside the full frame")
    return LineGeometry(points[0], points[1], float(width), float(width))


def _video_panel(frame, mask, title, detail, roi_bbox, panel_size, visible_mask=None):
    image = _overlay(frame, mask)
    if visible_mask is not None:
        green = np.zeros_like(image)
        green[:, :, 1] = 255
        blend = cv2.addWeighted(image, .6, green, .4, 0)
        image[visible_mask != 0] = blend[visible_mask != 0]
    x0, y0, x1, y1 = roi_bbox
    cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), (255, 180, 0), 1)
    width, height = panel_size
    panel = np.full((height + 64, width, 3), 255, dtype=np.uint8)
    _label(panel, title, (8, 19), width - 16, scale=.51)
    _label(panel, detail, (8, 39), width - 16, scale=.43)
    _label(panel, "Red: geometric band; green: visible observation", (8, 57), width - 16, scale=.40)
    panel[64:] = _fit_panel(image, width, height)
    return panel


def evaluate_video(input_path, output_path, *, roi=None, max_frames=None, start_frame=0,
                   initial_line=None, initial_width=6.0, include_legacy=False,
                   threads=1, ema_alpha=.25, ema_hold_ms=160.0, codec="mp4v",
                   config=None, config_path=None):
    from white_line.baseline import ADAPTER_VERSION, BaselineDetector
    from white_line.fixed import FIXED_VERSION, FixedDetector
    from white_line.legacy.lsd import WhiteLineDetector
    from experiments.legacy.observations import blend_geometry, geometry_from_mask, render_band
    from white_line.tracker import TemporalLineTracker

    for name, value, minimum in (("start_frame", start_frame, 0), ("threads", threads, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames must be a positive integer")
    if not math.isfinite(initial_width) or initial_width <= 0:
        raise ValueError("initial_width must be finite and positive")
    if not math.isfinite(ema_alpha) or not 0 < ema_alpha <= 1:
        raise ValueError("ema_alpha must be in (0, 1]")
    if not math.isfinite(ema_hold_ms) or ema_hold_ms < 0:
        raise ValueError("ema_hold_ms must be finite and nonnegative")
    if not isinstance(codec, str) or len(codec) != 4 or not codec.isascii():
        raise ValueError("codec must be a four-character ASCII code, e.g. mp4v")
    config = {} if config is None else config
    if not isinstance(config, dict):
        raise ValueError("Config root must be an object")
    parameters, tracker_parameters = config.get("detector", {}), config.get("tracker", {})
    if not isinstance(parameters, dict) or not isinstance(tracker_parameters, dict):
        raise ValueError("config.detector and config.tracker must be objects")
    if "detector" in tracker_parameters or "observer" in tracker_parameters:
        raise ValueError("config.tracker must contain scalar tracker settings, not detector/observer objects")
    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    relative_outputs = ("comparison.mp4", "frames.json", "frames.csv", "report.json")
    ensure_output_safety([input_path], output_path, relative_outputs, config_path)
    cv2.setNumThreads(threads)
    detector = FixedDetector(**parameters)
    tracker = TemporalLineTracker(detector=FixedDetector(**parameters), **tracker_parameters)
    legacy_parameters = {key: value for key, value in parameters.items() if key != "lsd_refine"}
    legacy = BaselineDetector(**legacy_parameters) if include_legacy else None
    defaults = {key: item.default for key, item in inspect.signature(WhiteLineDetector).parameters.items()
                if item.default is not inspect.Parameter.empty}
    effective_parameters = {**defaults, "lsd_refine": "STD", "use_hough_fallback": True, **parameters}
    tracker_defaults = {key: item.default for key, item in inspect.signature(TemporalLineTracker).parameters.items()
                        if item.default is not inspect.Parameter.empty and key not in ("detector", "observer")}
    source_digest = _file_sha256(input_path)
    capture, writer = cv2.VideoCapture(str(input_path)), None
    processed, first_timestamp, last_timestamp = 0, None, None
    latency_samples = {name: [] for name in ("fixed_detect_ms", "fixed_geometry_ms", "single_frame_ms",
                                            "ema_update_ms", "ema_total_ms", "tracker_total_ms")}
    if include_legacy:
        latency_samples["legacy_detect_ms"] = []
    status_counts = Counter()
    stop_reason = "end_of_stream"
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open video (empty, corrupt or unsupported): {input_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Input video has no valid FPS; cannot construct monotonic timestamps")
        reported_frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        reported_frames = int(reported_frames) if math.isfinite(reported_frames) and reported_frames > 0 else None
        for index in range(start_frame):
            success, _ = capture.read()
            if not success:
                raise ValueError(f"Video ended at frame {index}, before requested start_frame={start_frame}")
        success, frame = capture.read()
        if not success or frame is None:
            raise ValueError(f"Could not decode input frame {start_frame}")
        shape = frame.shape
        roi_bbox = validate_roi(roi, shape)
        x0, y0, x1, y1 = roi_bbox
        initial_geometry = _initial_geometry(initial_line, initial_width, shape)
        scale = min(640 / shape[1], 480 / shape[0], 1.0)
        panel_width = max(2, int(shape[1] * scale) // 2 * 2)
        panel_height = max(2, int(shape[0] * scale) // 2 * 2)
        panel_count = 4 if include_legacy else 3
        output_size = (panel_width * panel_count, panel_height + 64)
        output_path.mkdir(parents=True, exist_ok=True)
        video_path = output_path / "comparison.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*codec), fps, output_size)
        if not writer.isOpened():
            raise RuntimeError(f"VideoWriter could not open codec {codec!r} for {video_path}")
        ema_geometry, last_observation_ms = None, None
        json_path, csv_path = output_path / "frames.json", output_path / "frames.csv"
        with json_path.open("w", encoding="utf-8") as json_handle, csv_path.open("w", encoding="utf-8-sig", newline="") as csv_handle:
            fields = ["frame_id", "timestamp_ms", "decoder_timestamp_ms", *latency_samples,
                      "single_frame_status", "ema_status", "tracker_status", "tracker_confidence", "tracker_measured",
                      "tracker_reason", "tracker_reset_reason", "tracker_band_pixels", "tracker_visible_pixels"]
            csv_writer = csv.DictWriter(csv_handle, fieldnames=fields)
            csv_writer.writeheader()
            json_handle.write("[\n")
            try:
                while True:
                    frame_id = start_frame + processed
                    timestamp_ms = frame_id * 1000.0 / fps
                    decoder_timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                    if not math.isfinite(decoder_timestamp_ms) or decoder_timestamp_ms < 0:
                        decoder_timestamp_ms = None
                    if frame.shape != shape:
                        raise ValueError(f"Frame {frame_id} changed dimensions from {shape} to {frame.shape}")
                    cropped = np.ascontiguousarray(frame[y0:y1, x0:x1])
                    timings = {}
                    started = perf_counter_ns()
                    fixed_mask = detector.detect(cropped)
                    timings["fixed_detect_ms"] = (perf_counter_ns() - started) / 1_000_000
                    _validate_mask(fixed_mask, cropped, f"frame {frame_id}: fixed")
                    started = perf_counter_ns()
                    geometry = geometry_from_mask(fixed_mask)
                    if geometry is not None:
                        geometry = geometry.translated(x0, y0)
                    timings["fixed_geometry_ms"] = (perf_counter_ns() - started) / 1_000_000
                    timings["single_frame_ms"] = timings["fixed_detect_ms"] + timings["fixed_geometry_ms"]
                    fixed_full = np.zeros(shape[:2], dtype=np.uint8)
                    fixed_full[y0:y1, x0:x1] = fixed_mask
                    started = perf_counter_ns()
                    if geometry is not None:
                        ema_geometry = geometry if ema_geometry is None else blend_geometry(ema_geometry, geometry, ema_alpha)
                        last_observation_ms = timestamp_ms
                        ema_status = "measured"
                    elif last_observation_ms is not None and timestamp_ms - last_observation_ms <= ema_hold_ms:
                        ema_status = "held_without_motion_compensation"
                    else:
                        ema_geometry = None
                        ema_status = "lost"
                    ema_mask = render_band(shape[:2], ema_geometry) if ema_geometry is not None else np.zeros(shape[:2], np.uint8)
                    timings["ema_update_ms"] = (perf_counter_ns() - started) / 1_000_000
                    timings["ema_total_ms"] = timings["single_frame_ms"] + timings["ema_update_ms"]
                    started = perf_counter_ns()
                    tracked = tracker.process(frame, frame_id, timestamp_ms, roi_bbox=roi_bbox,
                                              initial_geometry=initial_geometry if processed == 0 else None)
                    timings["tracker_total_ms"] = (perf_counter_ns() - started) / 1_000_000
                    _validate_mask(tracked.geometry_band, frame, f"frame {frame_id}: tracked band")
                    _validate_mask(tracked.visible_mask, frame, f"frame {frame_id}: visible observation")
                    legacy_full = None
                    if legacy is not None:
                        started = perf_counter_ns()
                        legacy_mask = legacy.detect(cropped)
                        timings["legacy_detect_ms"] = (perf_counter_ns() - started) / 1_000_000
                        _validate_mask(legacy_mask, cropped, f"frame {frame_id}: legacy")
                        legacy_full = np.zeros(shape[:2], dtype=np.uint8)
                        legacy_full[y0:y1, x0:x1] = legacy_mask
                    band_stats, visible_stats = _mask_statistics(tracked.geometry_band), _mask_statistics(tracked.visible_mask)
                    record = {
                        "frame_id": frame_id, "timestamp_ms": timestamp_ms, "decoder_timestamp_ms": decoder_timestamp_ms,
                        "roi_bbox_xyxy_exclusive": list(roi_bbox), "timings_ms": timings,
                        "single_frame": {"status": "measured" if geometry is not None else "empty",
                                         "geometry": _jsonable(geometry), "band": _mask_statistics(fixed_full)},
                        "ema": {"status": ema_status, "geometry": _jsonable(ema_geometry), "band": _mask_statistics(ema_mask)},
                        "tracker": {"status": tracked.status, "confidence": float(tracked.confidence),
                                    "measured": bool(tracked.measured), "geometry": _jsonable(tracked.geometry),
                                    "motion": _jsonable(tracked.motion), "timings_ms": _jsonable(tracked.timings_ms),
                                    "reason": getattr(tracked, "reason", ""), "reset_reason": getattr(tracked, "reset_reason", ""),
                                    "visibility_status": getattr(tracked, "visibility_status", ""),
                                    "band": band_stats, "visible_observation": visible_stats},
                    }
                    if legacy_full is not None:
                        record["legacy"] = {"band": _mask_statistics(legacy_full)}
                    # Encoding, overlays, validation, CSV and JSON are outside algorithm timings.
                    panels = [
                        _video_panel(frame, fixed_full, "Fixed single frame", f"frame {frame_id} | {timings['single_frame_ms']:.2f} ms", roi_bbox, (panel_width, panel_height)),
                        _video_panel(frame, ema_mask, "Simple EMA geometry", f"{ema_status} | {timings['ema_total_ms']:.2f} ms", roi_bbox, (panel_width, panel_height)),
                        _video_panel(frame, tracked.geometry_band, "Motion-compensated tracker", f"{tracked.status} | {timings['tracker_total_ms']:.2f} ms", roi_bbox, (panel_width, panel_height), tracked.visible_mask),
                    ]
                    if legacy_full is not None:
                        panels.append(_video_panel(frame, legacy_full, "Legacy baseline", f"{timings['legacy_detect_ms']:.2f} ms", roi_bbox, (panel_width, panel_height)))
                    writer.write(np.concatenate(panels, axis=1))
                    if processed:
                        json_handle.write(",\n")
                    json_handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False))
                    csv_writer.writerow({"frame_id": frame_id, "timestamp_ms": timestamp_ms,
                                         "decoder_timestamp_ms": decoder_timestamp_ms, **timings,
                                         "single_frame_status": record["single_frame"]["status"], "ema_status": ema_status,
                                         "tracker_status": tracked.status, "tracker_confidence": tracked.confidence,
                                         "tracker_measured": tracked.measured, "tracker_reason": record["tracker"]["reason"],
                                         "tracker_reset_reason": record["tracker"]["reset_reason"],
                                         "tracker_band_pixels": band_stats["pixels"], "tracker_visible_pixels": visible_stats["pixels"]})
                    for name, value in timings.items():
                        latency_samples[name].append(value)
                    status_counts[tracked.status] += 1
                    processed += 1
                    first_timestamp = timestamp_ms if first_timestamp is None else first_timestamp
                    last_timestamp = timestamp_ms
                    if processed % 30 == 0:
                        print(f"Processed {processed} consecutive frames; frame={frame_id}, tracker={tracked.status}", flush=True)
                    if max_frames is not None and processed >= max_frames:
                        stop_reason = "requested_max_frames"
                        break
                    success, frame = capture.read()
                    if not success or frame is None:
                        break
            finally:
                json_handle.write("\n]\n")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not video_path.is_file() or not video_path.stat().st_size:
        raise RuntimeError(f"VideoWriter produced an empty file: {video_path}")
    verification = cv2.VideoCapture(str(video_path))
    try:
        success, decoded_output = verification.read()
        if not success or decoded_output is None or decoded_output.shape[1::-1] != output_size:
            raise RuntimeError(f"Encoded output video is not decodable at the expected dimensions: {video_path}")
    finally:
        verification.release()
    paths = {"video": str(video_path), "frames_json": str(json_path), "frames_csv": str(csv_path),
             "report": str(output_path / "report.json")}
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "One target line, one sequential tracker instance, fixed ROI or full frame. No ground-truth labels.",
        "limitations": "This run does not establish full-frame 1080p multi-target real-time performance or detection quality.",
        "source": {"path": str(input_path), "sha256": source_digest, "fps": fps, "reported_frame_count": reported_frames,
                   "width": shape[1], "height": shape[0]},
        "sequence": {"start_frame": start_frame, "processed_frames": processed, "frame_stride": 1,
                     "first_timestamp_ms": first_timestamp, "last_timestamp_ms": last_timestamp, "stop_reason": stop_reason,
                     "timestamp_source": "frame_id * 1000 / source FPS; decoder timestamps retained separately; assumes constant-rate input"},
        "settings": {"roi_bbox_xyxy_exclusive": list(roi_bbox), "max_frames": max_frames, "threads": threads,
                     "initial_line_full_frame": initial_line, "initial_width": initial_width, "include_legacy": include_legacy,
                     "ema_alpha": ema_alpha, "ema_hold_ms": ema_hold_ms, "codec": codec},
        "detector": {"version": FIXED_VERSION, "effective_parameters": effective_parameters},
        "tracker": {"effective_parameters": {**tracker_defaults, **tracker_parameters}},
        "legacy": {"version": ADAPTER_VERSION, "parameters": legacy_parameters} if include_legacy else None,
        "config_path": str(Path(config_path).resolve()) if config_path else None, "source_config": config,
        "source_files_sha256": _source_hashes(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "opencv": cv2.__version__, "numpy": np.__version__, "opencv_threads": cv2.getNumThreads()},
        "measurement": {
            "no_warmup": "All consecutive frames, including initialization/reacquisition, are retained in timing statistics.",
            "timed_scope": "Algorithm calls only; excludes video decoding/encoding, overlays, file I/O and validation.",
            "fixed_geometry_ms": "Extraction and translation of a line geometry from the corrected detector mask.",
            "single_frame_ms": "fixed_detect_ms + fixed_geometry_ms",
            "ema_total_ms": "single_frame_ms + EMA geometry update/band rendering; reuses the same fixed observation.",
            "tracker_total_ms": "Complete TemporalLineTracker.process wall time, including motion and local observation.",
            "ema_note": "Simple EMA has no camera-motion compensation or identity tracking; absent observations expire after ema_hold_ms.",
        },
        "summary": {"latency_ms": {name: {key: value for key, value in _latency_summary(samples).items() if key != "samples"}
                                    for name, samples in latency_samples.items()}, "tracker_status_counts": dict(status_counts)},
        "output_video": {"width": output_size[0], "height": output_size[1], "fps": fps}, "paths": paths,
    }
    Path(paths["report"]).write_text(json.dumps(_jsonable(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Processed {processed} consecutive frames. Video report: {paths['report']}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare corrected single-frame, simple EMA and single-target motion tracking.")
    parser.add_argument("--input", required=True, help="Input video path, relative to current working directory")
    parser.add_argument("--output", help="Default project outputs/video")
    parser.add_argument("--config", help="Optional JSON with detector and tracker settings")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--initial-line", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"), help="Full-frame coordinates on the first processed frame")
    parser.add_argument("--initial-width", type=float, default=6.0)
    parser.add_argument("--include-legacy", action="store_true", help="Also run the slower legacy detector on every frame")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--ema-alpha", type=float, default=.25)
    parser.add_argument("--ema-hold-ms", type=float, default=160.0)
    parser.add_argument("--codec", default="mp4v")
    args = parser.parse_args(argv)
    try:
        config_path = Path(args.config).resolve() if args.config else None
        config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path else {}
        evaluate_video(Path(args.input).resolve(), _resolved_argument(args.output, "outputs/video"),
                       roi=args.roi, max_frames=args.max_frames, start_frame=args.start_frame,
                       initial_line=args.initial_line, initial_width=args.initial_width,
                       include_legacy=args.include_legacy, threads=args.threads, ema_alpha=args.ema_alpha,
                       ema_hold_ms=args.ema_hold_ms, codec=args.codec, config=config, config_path=config_path)
    except (OSError, ValueError, TypeError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0

