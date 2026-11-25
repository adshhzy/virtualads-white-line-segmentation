"""Static, unlabeled comparison of legacy and corrected geometric-band detectors."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from experiments.benchmarks.benchmark import (
    PROJECT_ROOT, _decode_image, _discover_images, _fit_panel, _label,
    _latency_summary, _mask_statistics, _overlay, _resolved_argument, _sha256,
    _summarize_profiles, _validate_mask, _validate_profile, _write_image,
)


VARIANTS = ("baseline", "fixed_adv", "fixed_std")
PROFILE_NOTE = (
    "Separate instrumented passes. Stage milliseconds are exclusive of nested "
    "instrumented stages; native_lsd and segment_filter are measured separately. "
    "Instrumentation adds overhead; uninstrumented work is not fully represented. "
    "Do not substitute stage times for uninstrumented detect() latency."
)


def ensure_output_safety(input_paths, output_path, relative_outputs, config_path=None):
    """Check all concrete destinations, including resolved symlink targets."""
    protected = {Path(path).resolve() for path in input_paths}
    if config_path is not None:
        protected.add(Path(config_path).resolve())
    output_path = Path(output_path).resolve()
    if output_path in protected:
        raise ValueError(f"Output directory collides with an input/config file: {output_path}")
    for relative in relative_outputs:
        destination = (output_path / relative).resolve()
        if destination in protected:
            raise ValueError(f"Output would overwrite an input/config file: {destination}")
        if output_path not in destination.parents:
            raise ValueError(f"Output escapes the selected output directory: {destination}")


def mask_agreement(reference, candidate):
    """Descriptive agreement only: reference is another prediction, never ground truth."""
    if reference.shape != candidate.shape or reference.ndim != 2 or not reference.size:
        raise ValueError("Agreement requires nonempty masks of the same 2-D shape")
    reference, candidate = reference != 0, candidate != 0
    changed = int(np.count_nonzero(reference != candidate))
    return {
        "pixel_agreement": 1.0 - changed / reference.size,
        "changed_pixels": changed,
        "added_band_pixels": int(np.count_nonzero(candidate & ~reference)),
        "removed_band_pixels": int(np.count_nonzero(reference & ~candidate)),
        "reference_band_pixels": int(np.count_nonzero(reference)),
        "candidate_band_pixels": int(np.count_nonzero(candidate)),
    }


def _variant_detectors(config):
    from white_line.baseline import ADAPTER_VERSION, BaselineDetector
    from white_line.fixed import FIXED_VERSION, FixedDetector
    from white_line.legacy.lsd import WhiteLineDetector

    common = config.get("detector", {})
    overrides = config.get("variants", {})
    if not isinstance(common, dict) or not isinstance(overrides, dict):
        raise ValueError("config.detector and config.variants must be objects")
    if set(overrides) - set(VARIANTS):
        raise ValueError("config.variants contains an unknown detector name")
    defaults = {key: parameter.default for key, parameter in inspect.signature(WhiteLineDetector).parameters.items()
                if parameter.default is not inspect.Parameter.empty}
    detectors, metadata = {}, {}
    for name in VARIANTS:
        override = overrides.get(name, {})
        if not isinstance(override, dict):
            raise ValueError(f"config.variants.{name} must be an object")
        parameters = {**common, **override}
        if name == "baseline":
            detector = BaselineDetector(**parameters)
            effective = {**defaults, **parameters}
            version = ADAPTER_VERSION
        else:
            refinement = "ADV" if name == "fixed_adv" else "STD"
            if "lsd_refine" in parameters and parameters["lsd_refine"] != refinement:
                raise ValueError(f"{name} requires lsd_refine={refinement!r}")
            parameters["lsd_refine"] = refinement
            detector = FixedDetector(**parameters)
            effective = {**defaults, "use_hough_fallback": True, **parameters}
            version = FIXED_VERSION
        detectors[name] = detector
        metadata[name] = {"version": version, "parameters": parameters, "effective_parameters": effective}
    return detectors, metadata


def _source_hashes():
    sources = [*sorted((PROJECT_ROOT / "core").rglob("*.py")),
               *sorted((PROJECT_ROOT / "core").rglob("*.c")),
               *sorted((PROJECT_ROOT / "white_line").glob("*.py")),
               *sorted((PROJECT_ROOT / "experiments").rglob("*.py")),
               *sorted((PROJECT_ROOT / "examples").rglob("*.py")),
               *sorted((PROJECT_ROOT / "white_line" / "legacy").glob("*.py"))]
    return {path.relative_to(PROJECT_ROOT).as_posix(): _sha256(path.read_bytes()) for path in sources}


def _comparison_sheet(records, output_path):
    panel_width, panel_height, heading = 360, 240, 68
    row_height = panel_height + heading
    if len(records) * row_height > 65000:
        raise ValueError("Too many images for a single JPEG comparison sheet")
    sheet = np.full((len(records) * row_height, panel_width * 4, 3), 255, dtype=np.uint8)
    for index, record in enumerate(records):
        row = sheet[index * row_height:(index + 1) * row_height]
        image, _ = _decode_image(Path(record["source"]["path"]))
        _label(row, record["source"]["relative_path"], (8, 17), row.shape[1] - 16)
        _label(row, "Original", (8, 42), panel_width - 16)
        row[heading:, :panel_width] = _fit_panel(image, panel_width, panel_height)
        for column, name in enumerate(VARIANTS, 1):
            result = record["variants"][name]
            overlay, _ = _decode_image(Path(result["paths"]["overlay"]))
            left = column * panel_width
            _label(row, name + " | inferred geometric band", (left + 8, 37), panel_width - 16)
            _label(row, f"mean {result['latency_ms']['mean']:.3f} / p95 {result['latency_ms']['p95']:.3f} ms",
                   (left + 8, 57), panel_width - 16)
            row[heading:, left:left + panel_width] = _fit_panel(overlay, panel_width, panel_height)
    _write_image(output_path, sheet)


def run_comparison(input_path, output_path, *, repeats=10, warmup=1,
                   profile_repeats=1, threads=1, config=None, config_path=None):
    from white_line.profiling import profile_detector

    for name, value, minimum in (("repeats", repeats, 1), ("warmup", warmup, 0),
                                 ("profile_repeats", profile_repeats, 0), ("threads", threads, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    config = {} if config is None else config
    if not isinstance(config, dict):
        raise ValueError("Config root must be an object")
    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    files, source_root = _discover_images(input_path, output_path)
    planned = [Path(name) for name in ("report.json", "metrics.csv", "contact_sheet.jpg")]
    for source in files:
        relative = source.relative_to(source_root)
        planned.extend(Path(kind) / variant / relative.parent / (relative.name + ".png")
                       for kind in ("masks", "overlays") for variant in VARIANTS)
    ensure_output_safety(files, output_path, planned, config_path)
    detectors, metadata = _variant_detectors(config)
    cv2.setNumThreads(threads)
    output_path.mkdir(parents=True, exist_ok=True)
    records, pooled, pooled_profiles = [], {name: [] for name in VARIANTS}, {name: [] for name in VARIANTS}
    for source in files:
        image, digest = _decode_image(source)
        relative = source.relative_to(source_root)
        results, masks = {}, {}
        for name, detector in detectors.items():
            for _ in range(warmup):
                detector.detect(image)
            samples = []
            for _ in range(repeats):
                started = perf_counter_ns()
                mask = detector.detect(image)
                elapsed = perf_counter_ns() - started
                samples.append(elapsed / 1_000_000)
            _validate_mask(mask, image, f"{relative}: {name}")
            masks[name] = mask.copy()
            results[name] = {"latency_ms": _latency_summary(samples), "mask": _mask_statistics(mask)}
            pooled[name].extend(samples)
        # All uninstrumented timings for this image complete before any profiling or I/O.
        for name, detector in detectors.items():
            profiles = []
            for _ in range(profile_repeats):
                profile_mask, stages = profile_detector(detector, image)
                _validate_mask(profile_mask, image, f"{relative}: {name} profile")
                _validate_profile(stages)
                if not np.array_equal(masks[name], profile_mask):
                    raise ValueError(f"{relative}: profiling changed the {name} mask")
                profiles.append({stage: dict(item) for stage, item in stages.items()})
            pooled_profiles[name].extend(profiles)
            mask_path = output_path / "masks" / name / relative.parent / (relative.name + ".png")
            overlay_path = output_path / "overlays" / name / relative.parent / (relative.name + ".png")
            _write_image(mask_path, masks[name])
            _write_image(overlay_path, _overlay(image, masks[name]))
            results[name].update({"profile_stages": _summarize_profiles(profiles),
                                  "paths": {"mask": str(mask_path), "overlay": str(overlay_path)}})
        agreements = {f"{left}_vs_{right}": mask_agreement(masks[left], masks[right])
                      for left, right in (("baseline", "fixed_adv"), ("baseline", "fixed_std"),
                                          ("fixed_adv", "fixed_std"))}
        records.append({"source": {"path": str(source), "relative_path": relative.as_posix(),
                                    "sha256": digest, "width": image.shape[1], "height": image.shape[0]},
                        "variants": results, "agreement": agreements})
        print(relative.as_posix() + ": " + ", ".join(
            f"{name} {results[name]['latency_ms']['mean']:.3f} ms" for name in VARIANTS), flush=True)
    paths = {name: str(output_path / filename) for name, filename in
             (("report", "report.json"), ("metrics", "metrics.csv"), ("contact_sheet", "contact_sheet.jpg"))}
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "description": "Unlabeled geometric-band comparison; agreement measures prediction changes, not correctness.",
        "agreement_note": "pixel_agreement includes background; large background areas can dominate the value.",
        "input_path": str(input_path), "config_path": str(Path(config_path).resolve()) if config_path else None,
        "source_config": config, "detectors": metadata, "source_files_sha256": _source_hashes(),
        "settings": {"repeats": repeats, "warmup": warmup, "profile_repeats": profile_repeats, "threads": threads},
        "environment": {"python": platform.python_version(), "python_executable": sys.executable,
                        "platform": platform.platform(), "opencv": cv2.__version__, "numpy": np.__version__,
                        "opencv_threads_effective": cv2.getNumThreads()},
        "measurement": {"timed_scope": "detector.detect only; excludes I/O, visualization and profiling",
                        "variant_order": list(VARIANTS), "profile_note": PROFILE_NOTE},
        "summary": {name: {"latency_ms": _latency_summary(pooled[name]),
                           "profile_stages": _summarize_profiles(pooled_profiles[name])} for name in VARIANTS},
        "images": records, "paths": paths,
    }
    with Path(paths["metrics"]).open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["source", "sha256", "variant", "mean_ms", "p95_ms", "min_ms", "max_ms", "mask_pixels", "mask_ratio",
                  "pixel_agreement_with_baseline", "changed_pixels_from_baseline"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for name in VARIANTS:
                result = record["variants"][name]
                agreement = record["agreement"].get(f"baseline_vs_{name}", {})
                writer.writerow({"source": record["source"]["relative_path"], "sha256": record["source"]["sha256"],
                                 "variant": name, **{f"{key}_ms": result["latency_ms"][key] for key in ("mean", "p95", "min", "max")},
                                 "mask_pixels": result["mask"]["pixels"], "mask_ratio": result["mask"]["ratio"],
                                 "pixel_agreement_with_baseline": agreement.get("pixel_agreement"),
                                 "changed_pixels_from_baseline": agreement.get("changed_pixels")})
    _comparison_sheet(records, Path(paths["contact_sheet"]))
    Path(paths["report"]).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Comparison report: {paths['report']}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare baseline, fixed ADV and fixed STD without ground-truth labels.")
    parser.add_argument("--input", help="Image or directory; default project data/samples/jpeg")
    parser.add_argument("--output", help="Default project outputs/comparison")
    parser.add_argument("--config", help="Optional JSON with detector shared parameters and variants overrides")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--profile-repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        config_path = Path(args.config).resolve() if args.config else None
        config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path else {}
        run_comparison(_resolved_argument(args.input, "data/samples/jpeg"),
                       _resolved_argument(args.output, "outputs/comparison"),
                       repeats=args.repeats, warmup=args.warmup, profile_repeats=args.profile_repeats,
                       threads=args.threads, config=config, config_path=config_path)
    except (OSError, ValueError, TypeError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0

