"""Repeatable latency and geometric-band diagnostics for ROI detectors.

Images, serialization and visualization are outside the timed detect() calls.
Stage profiling is a separate, instrumented pass and is not latency evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
BENCHMARK_DEFAULTS = {
    "warmup": 3,
    "repeats": 30,
    "profile_repeats": 5,
    "opencv_threads": 1,
}
PROFILE_NOTE = (
    "Separate instrumented runs; stage ms are exclusive of nested instrumented "
    "methods. fit_and_select excludes white_band_refinement. HSV conversion, "
    "percentile calculation and Python orchestration are not fully represented. "
    "Instrumentation adds overhead; stage times do not replace detect() latency."
)


def create_detector(name, parameters):
    """Small extension point: register another class with detect()/profile()."""
    from white_line.baseline import BaselineDetector

    factories = {"baseline": BaselineDetector}
    if name not in factories:
        raise ValueError(f"Unknown detector {name!r}; available: {', '.join(factories)}")
    return factories[name](**parameters)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _latency_summary(samples):
    values = np.asarray(samples, dtype=np.float64)
    if values.size == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None,
                "min": None, "max": None, "samples": []}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "min": float(values.min()),
        "max": float(values.max()),
        "samples": [float(value) for value in values],
    }


def _validate_settings(settings):
    unknown = set(settings) - set(BENCHMARK_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown benchmark settings: {', '.join(sorted(unknown))}")
    for key, value in settings.items():
        lower_bound = 1 if key == "repeats" else 0
        if isinstance(value, bool) or not isinstance(value, int) or value < lower_bound:
            raise ValueError(f"benchmark.{key} must be an integer >= {lower_bound}")


def _load_config(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError("Config root must be a JSON object")
    for key in ("detector", "benchmark"):
        if not isinstance(config.get(key, {}), dict):
            raise ValueError(f"config.{key} must be a JSON object")
    return config


def _discover_images(input_path, output_path):
    source_directory = input_path.parent if input_path.is_file() else input_path
    if output_path == source_directory or output_path in source_directory.parents:
        raise ValueError("Output directory must not equal or contain the input directory")
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported input image extension: {input_path}")
        return [input_path], input_path.parent
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input image path does not exist: {input_path}")
    if input_path == output_path:
        raise ValueError("Output directory must differ from the input directory")
    excluded_output = output_path if input_path in output_path.parents else None
    files = [path for path in input_path.rglob("*")
             if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
             and (excluded_output is None or excluded_output not in path.resolve().parents)]
    files.sort(key=lambda path: path.relative_to(input_path).as_posix().casefold())
    if not files:
        raise ValueError(f"No supported images found recursively in: {input_path}")
    return files, input_path


def _check_output_collisions(files, source_root, output_path, config_path):
    protected = {path.resolve() for path in files}
    if config_path is not None:
        protected.add(Path(config_path).resolve())
    planned = [output_path / name for name in ("report.json", "metrics.csv", "contact_sheet.jpg")]
    for image_path in files:
        relative = image_path.relative_to(source_root)
        planned.extend(output_path / directory / relative.parent / (relative.name + ".png")
                       for directory in ("masks", "overlays"))
    for path in planned:
        if path.resolve() in protected:
            raise ValueError(f"Output would overwrite an input or config file: {path}")


def _decode_image(path):
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Input image is empty: {path}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {path}")
    return image, _sha256(data)


def _write_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    parameters = [cv2.IMWRITE_JPEG_QUALITY, 92] if path.suffix == ".jpg" else []
    success, encoded = cv2.imencode(path.suffix, image, parameters)
    if not success:
        raise RuntimeError(f"OpenCV could not encode output: {path}")
    path.write_bytes(encoded.tobytes())


def _validate_mask(mask, image, context):
    if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
            or mask.shape != image.shape[:2]):
        raise ValueError(f"{context}: detector must return uint8 mask with shape {image.shape[:2]}")
    if not np.all((mask == 0) | (mask == 255)):
        raise ValueError(f"{context}: detector mask must contain only 0 and 255")


def _mask_statistics(mask):
    ys, xs = np.nonzero(mask)
    pixels = int(xs.size)
    bbox = None if not pixels else [
        int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1,
    ]
    return {"pixels": pixels, "ratio": pixels / int(mask.size),
            "bbox_xyxy_exclusive": bbox}


def _overlay(image, mask):
    red = np.zeros_like(image)
    red[:, :, 2] = 255
    blend = cv2.addWeighted(image, 0.55, red, 0.45, 0)
    result = image.copy()
    result[mask != 0] = blend[mask != 0]
    return result


def _validate_profile(stages):
    if not isinstance(stages, dict):
        raise ValueError("profile() stages must be a dict")
    for name, item in stages.items():
        if not isinstance(name, str) or not isinstance(item, dict):
            raise ValueError("Each profile stage must map a string name to a dict")
        ms, calls = item.get("ms"), item.get("calls")
        if (isinstance(ms, bool) or not isinstance(ms, (int, float))
                or not math.isfinite(ms) or ms < 0):
            raise ValueError(f"Stage {name!r} must have finite nonnegative ms")
        if isinstance(calls, bool) or not isinstance(calls, int) or calls < 0:
            raise ValueError(f"Stage {name!r} must have integer nonnegative calls")


def _summarize_profiles(profiles):
    names = sorted({name for stages in profiles for name in stages})
    summary = {}
    for name in names:
        # A stage omitted on a run is treated as uncalled on that run.
        measurements = [stages.get(name, {"ms": 0.0, "calls": 0}) for stages in profiles]
        calls = [measurement["calls"] for measurement in measurements]
        summary[name] = {
            "exclusive_ms": _latency_summary([measurement["ms"] for measurement in measurements]),
            "calls_per_profile": calls,
            "total_calls": sum(calls),
            "mean_calls_per_profile": sum(calls) / len(calls),
        }
    return summary


def _fit_panel(image, width, height):
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                max(1, round(image.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    panel[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return panel


def _label(image, text, position, max_width, scale=0.48):
    # OpenCV's built-in font has ASCII glyphs; JSON/CSV keep the original Unicode.
    text = text.encode("ascii", errors="backslashreplace").decode("ascii")
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_width:
        while text and cv2.getTextSize(text + "...", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_width:
            text = text[:-1]
        text += "..."
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (35, 35, 35), 1, cv2.LINE_AA)


def _contact_sheet(records, path):
    columns = min(3, math.ceil(math.sqrt(len(records))))
    rows = math.ceil(len(records) / columns)
    panel_width, panel_height, heading = 400, 260, 70
    cell_width, cell_height = panel_width * 2, panel_height + heading
    if rows * cell_height > 65000:
        raise ValueError("Too many images for one JPEG contact sheet; use a smaller input set")
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 255, dtype=np.uint8)
    for index, record in enumerate(records):
        original, _ = _decode_image(Path(record["source"]["path"]))
        overlay, _ = _decode_image(Path(record["paths"]["overlay"]))
        top, left = (index // columns) * cell_height, (index % columns) * cell_width
        cell = sheet[top:top + cell_height, left:left + cell_width]
        _label(cell, record["source"]["relative_path"], (8, 18), cell_width - 16)
        latency = record["latency_ms"]
        _label(cell, f"mean {latency['mean']:.3f} ms | median {latency['median']:.3f} ms | p95 {latency['p95']:.3f} ms",
               (8, 38), cell_width - 16)
        _label(cell, "Original", (8, 60), panel_width - 16)
        _label(cell, "Geometric band (red); visibility unknown", (panel_width + 8, 60), panel_width - 16)
        cell[heading:, :panel_width] = _fit_panel(original, panel_width, panel_height)
        cell[heading:, panel_width:] = _fit_panel(overlay, panel_width, panel_height)
    _write_image(path, sheet)


def _detector_metadata(name, parameters):
    metadata = {"name": name, "parameters": parameters}
    if name == "baseline":
        from white_line.baseline import ADAPTER_VERSION, MASK_SEMANTICS, WhiteLineDetector

        defaults = {key: param.default for key, param in inspect.signature(WhiteLineDetector).parameters.items()
                    if param.default is not inspect.Parameter.empty}
        metadata.update({"adapter_version": ADAPTER_VERSION,
                         "mask_semantics": MASK_SEMANTICS,
                         "effective_parameters": {**defaults, **parameters}})
    source_paths = [PROJECT_ROOT / "white_line" / "baseline.py",
                    PROJECT_ROOT / "experiments" / "benchmarks" / "benchmark.py",
                    *sorted((PROJECT_ROOT / "white_line" / "legacy").glob("*.py"))]
    metadata["source_files_sha256"] = {
        path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path.read_bytes())
        for path in source_paths if path.is_file()
    }
    return metadata


def _write_csv(path, records):
    columns = ["source", "sha256", "width", "height", "mask_pixels", "mask_ratio",
               "bbox_x0", "bbox_y0", "bbox_x1_exclusive", "bbox_y1_exclusive",
               "mean_ms", "median_ms", "p95_ms", "min_ms", "max_ms", "repeats",
               "mask_path", "overlay_path"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for record in records:
            source, mask, latency = record["source"], record["mask"], record["latency_ms"]
            bbox = mask["bbox_xyxy_exclusive"] or [None] * 4
            row = {"source": source["relative_path"], "sha256": source["sha256"],
                   "width": source["width"], "height": source["height"],
                   "mask_pixels": mask["pixels"], "mask_ratio": mask["ratio"],
                   "bbox_x0": bbox[0], "bbox_y0": bbox[1],
                   "bbox_x1_exclusive": bbox[2], "bbox_y1_exclusive": bbox[3],
                   "repeats": latency["count"], "mask_path": record["paths"]["mask"],
                   "overlay_path": record["paths"]["overlay"]}
            row.update({f"{key}_ms": latency[key] for key in ("mean", "median", "p95", "min", "max")})
            writer.writerow(row)


def run_benchmark(input_path, output_path, detector_parameters=None, benchmark_settings=None,
                  detector_name="baseline", config_path=None, source_config=None):
    """Run one sequentially reused detector; return the JSON-serializable report."""
    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    parameters = {} if detector_parameters is None else dict(detector_parameters)
    settings = {**BENCHMARK_DEFAULTS, **(benchmark_settings or {})}
    _validate_settings(settings)
    files, source_root = _discover_images(input_path, output_path)
    _check_output_collisions(files, source_root, output_path, config_path)
    cv2.setNumThreads(settings["opencv_threads"])
    detector = create_detector(detector_name, parameters)
    metadata = _detector_metadata(detector_name, parameters)
    output_path.mkdir(parents=True, exist_ok=True)
    records, all_latencies, all_profiles = [], [], []
    for image_path in files:
        image, digest = _decode_image(image_path)
        relative = image_path.relative_to(source_root)
        for _ in range(settings["warmup"]):
            detector.detect(image)
        latencies = []
        for _ in range(settings["repeats"]):
            started = perf_counter_ns()
            mask = detector.detect(image)
            elapsed_ns = perf_counter_ns() - started
            latencies.append(elapsed_ns / 1_000_000)
        _validate_mask(mask, image, str(relative))
        # Preserve the timed result even if a later profile reuses detector buffers.
        mask = mask.copy()
        profiles = []
        for _ in range(settings["profile_repeats"]):
            profile_mask, stages = detector.profile(image)
            _validate_mask(profile_mask, image, f"{relative} profile")
            _validate_profile(stages)
            if not np.array_equal(mask, profile_mask):
                raise ValueError(f"{relative}: profile() changed the mask relative to detect()")
            profiles.append({name: dict(values) for name, values in stages.items()})
        mask_path = output_path / "masks" / relative.parent / (relative.name + ".png")
        overlay_path = output_path / "overlays" / relative.parent / (relative.name + ".png")
        _write_image(mask_path, mask)
        _write_image(overlay_path, _overlay(image, mask))
        record = {
            "source": {"path": str(image_path), "relative_path": relative.as_posix(),
                       "sha256": digest, "width": int(image.shape[1]), "height": int(image.shape[0])},
            "mask": _mask_statistics(mask),
            "latency_ms": _latency_summary(latencies),
            "profile": {"repeats": settings["profile_repeats"], "note": PROFILE_NOTE,
                        "stages": _summarize_profiles(profiles)},
            "paths": {"mask": str(mask_path), "overlay": str(overlay_path)},
        }
        records.append(record)
        all_latencies.extend(latencies)
        all_profiles.extend(profiles)
        timing = record["latency_ms"]
        print(f"{relative.as_posix()}: mean={timing['mean']:.3f} ms, "
              f"median={timing['median']:.3f} ms, p95={timing['p95']:.3f} ms, "
              f"band={record['mask']['ratio']:.2%}", flush=True)

    paths = {"report": str(output_path / "report.json"),
             "metrics": str(output_path / "metrics.csv"),
             "contact_sheet": str(output_path / "contact_sheet.jpg"),
             "masks": str(output_path / "masks"), "overlays": str(output_path / "overlays")}
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Geometric line-band diagnostics; visibility is unknown. No manual labels supplied.",
        "environment": {"python": platform.python_version(), "python_executable": sys.executable,
                        "platform": platform.platform(), "machine": platform.machine(),
                        "processor": platform.processor(), "logical_cpu_count": os.cpu_count(),
                        "opencv": cv2.__version__, "numpy": np.__version__,
                        "opencv_threads_requested": settings["opencv_threads"],
                        "opencv_threads_effective": cv2.getNumThreads(),
                        "opencv_optimized": cv2.useOptimized(),
                        "opencl_enabled": bool(cv2.ocl.useOpenCL())},
        "config": {"path": str(Path(config_path).resolve()) if config_path else None,
                   "source": source_config, "detector": metadata, "benchmark": settings},
        "input_path": str(input_path),
        "measurement": {"clock": "time.perf_counter_ns", "unit": "milliseconds",
                        "timed_scope": "Only detector.detect(image_bgr); excludes image I/O and saving",
                        "warmup_scope": "Per input image, using the same sequentially reused detector",
                        "percentile_method": "NumPy percentile default linear interpolation",
                        "profile_note": PROFILE_NOTE},
        "summary": {"image_count": len(records), "pooled_latency_ms": _latency_summary(all_latencies),
                    "profile_stages": _summarize_profiles(all_profiles)},
        "images": records,
        "paths": paths,
    }
    _write_csv(Path(paths["metrics"]), records)
    _contact_sheet(records, Path(paths["contact_sheet"]))
    Path(paths["report"]).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                     encoding="utf-8")
    print(f"Report: {paths['report']}", flush=True)
    return report


def _resolved_argument(value, default):
    return (PROJECT_ROOT / default).resolve() if value is None else Path(value).resolve()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark ROI geometric line-band detection.")
    parser.add_argument("--config", help="JSON config; default: project configs/baseline.json")
    parser.add_argument("--input", help="Image or recursive directory; default: project data/samples/jpeg")
    parser.add_argument("--output", help="Output directory; default: project outputs/baseline")
    parser.add_argument("--detector", default="baseline", help="Detector factory name (default: baseline)")
    parser.add_argument("--warmup", type=int, help="Warmup calls per image, >= 0")
    parser.add_argument("--repeats", type=int, help="Timed calls per image, >= 1")
    parser.add_argument("--profile-repeats", type=int, help="Separate profiling calls per image, >= 0")
    parser.add_argument("--threads", type=int, help="OpenCV threads, >= 0; 0 disables threading")
    args = parser.parse_args(argv)
    try:
        config_path = _resolved_argument(args.config, "configs/baseline.json")
        config = _load_config(config_path)
        settings = {**BENCHMARK_DEFAULTS, **config.get("benchmark", {})}
        for option, key in ((args.warmup, "warmup"), (args.repeats, "repeats"),
                            (args.profile_repeats, "profile_repeats"), (args.threads, "opencv_threads")):
            if option is not None:
                settings[key] = option
        run_benchmark(
            _resolved_argument(args.input, "data/samples/jpeg"),
            _resolved_argument(args.output, "outputs/baseline"),
            detector_parameters=config.get("detector", {}), benchmark_settings=settings,
            detector_name=args.detector, config_path=config_path, source_config=config,
        )
    except (OSError, ValueError, TypeError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0

