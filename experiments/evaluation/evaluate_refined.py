"""Independent refined-observer comparisons with shared frozen width calibration.

The two historical packages are immutable. A separate, explicitly timed width
warmup uses the frozen full-line package; every full-line candidate receives the
same profile. Photographic inputs have no pixel/physical ground truth.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np

from experiments.evaluation.evaluate_calibrated import _jsonable, _label, _panel, _write_image, _write_json
from experiments.evaluation.evaluate_full_line import (REGION_IDS, algorithm_call, compose_result,
    geometry_changes, geometry_truth_error, sha256)
from experiments.evaluation.evaluate_protection import (GT_FIELDS, SceneAdvertisement, _statistics,
    aligned_output_metrics, normalized_mask, protection_metrics)
from white_line.observations import LineGeometry
from white_line.protection_compositing import composite_ad

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METHODS = ("protection_v1", "full_line_v1", "profile_ema", "profile_adaptive", "hybrid_adaptive")
METHOD_OPTIONS = ("protection_v1", "full_line_v1", "lsd_ema", "profile_ema", "hybrid_ema",
                  "lsd_adaptive", "profile_adaptive", "hybrid_adaptive")


def runtime_metadata():
    """Read configuration only; never change BLAS/OS/environment settings."""
    blas = []
    if os.name == "nt":
        for dll in (Path(np.__file__).resolve().parent.parent / "numpy.libs").glob("*openblas*.dll"):
            library = ctypes.CDLL(str(dll))
            for symbol in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads64_", "openblas_get_num_threads"):
                try:
                    getter = getattr(library, symbol)
                    getter.argtypes, getter.restype = [], ctypes.c_int
                    blas.append(dict(library=str(dll), getter=symbol, configured_thread_limit=getter()))
                    break
                except AttributeError:
                    continue
    return dict(opencv_version=cv2.__version__, numpy_version=np.__version__, platform=platform.platform(),
        python_version=sys.version, python_executable=sys.executable, opencv_threads=cv2.getNumThreads(),
        thread_environment={key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        numpy_blas_configured_threads=blas,
        thread_note="Configured limits, not a measurement of active native threads during each process call.")


def source_hashes():
    paths = list((ROOT / "white_line").rglob("*.py")) + list((ROOT / "white_line/baselines").rglob("*.json"))
    paths += list((ROOT / "core").rglob("*.py")) + list((ROOT / "core").rglob("*.c"))
    paths += list((ROOT / "experiments").rglob("*.py")) + list((ROOT / "examples").rglob("*.py"))
    paths += list((ROOT / "configs").rglob("*.json")) + [ROOT / "scripts/evaluation/run_refined_compare.py"]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(paths))}


def factory(method, *, session_id, units="metres", width_profile=None):
    if method == "protection_v1":
        from white_line.baselines.protection_v1.protection import ProtectedWhiteLineSegmenter
        return ProtectedWhiteLineSegmenter(estimate_motion=True)
    kwargs = dict(match_id=session_id, coordinate_units=units, estimate_motion=True)
    if width_profile is not None:
        kwargs["width_profile"] = width_profile
    if method == "full_line_v1":
        from white_line.baselines.full_line_v1.full_line import FullLineSegmenter
    else:
        from white_line.full_line import FullLineSegmenter
        observer, tracker = method.rsplit("_", 1)
        kwargs.update(observer_mode=observer, tracking_mode=tracker)
    return FullLineSegmenter(**kwargs)


class SessionAlgorithms:
    """Reusable CPU lifecycle used by offline scoring and live E2E workers."""
    def __init__(self, methods=DEFAULT_METHODS, *, pipeline_factory=factory, fallback_width=.12):
        if not methods or len(set(methods)) != len(methods) or not set(methods) <= set(METHOD_OPTIONS):
            raise ValueError("Unknown or duplicate comparison methods")
        self.methods = tuple(methods)
        self.factory, self.fallback_width = pipeline_factory, fallback_width
        self.session = None
        self.pipelines, self.profiles = {}, {}
        self.reference = None

    def prepare(self, sample):
        session = str(sample.metadata.get("width_session_id", sample.scene_id))
        direct = sample.world_to_image is None
        if session != self.session:
            self.session = session
            self.units = "normalized_pitch_chart" if sample.metadata.get("kind") == "real_contiguous_broadcast_frames" else "metres"
            self.pipelines = {m: self.factory(m, session_id=session, units=self.units) for m in self.methods if direct or m == "protection_v1"}
            self.reference = None if direct else self.factory("full_line_v1", session_id=session, units=self.units)
            self.frozen = direct
            self.profiles[session] = {"mode": "pixel_priors" if direct else "shared_frozen_full_line_v1_warmup",
                "units": "pixels" if direct else self.units, "warmup_frames": 0, "profile": None}
        profile_record = self.profiles[session]
        if sample.phase == "warmup":
            profile_record["warmup_frames"] += 1
            rows = {}
            if not direct:
                start = perf_counter()
                diagnostics = algorithm_call(self.reference, "full_line_v1", sample, warmup=True)
                rows["shared_width_calibration"] = {"process_ms": (perf_counter() - start) * 1000., "diagnostics": diagnostics}
            for method in self.methods:
                if not direct and method != "protection_v1":
                    rows[method] = {"shared_profile_from": "frozen_full_line_v1", "process_ms": None}
                else:
                    start = perf_counter()
                    result = algorithm_call(self.pipelines[method], method, sample, warmup=True)
                    rows[method] = {"process_ms": (perf_counter() - start) * 1000., "diagnostics": result.diagnostics}
            return rows
        if sample.phase != "live":
            raise ValueError("Unknown lifecycle phase")
        if not self.frozen:
            start = perf_counter()
            profile = self.reference.freeze_widths(fallback_widths=self.fallback_width)
            profile_record.update(profile=profile, freeze_ms=(perf_counter() - start) * 1000., explicit_fallback=self.fallback_width)
            start = perf_counter()
            for method in self.methods:
                if method != "protection_v1":
                    # Load the same immutable profile, including the historical
                    # comparison. Its live algorithm remains the frozen code.
                    self.pipelines[method] = self.factory(method, session_id=session, units=self.units, width_profile=profile)
            profile_record["candidate_profile_load_ms"] = (perf_counter() - start) * 1000.
            self.frozen = True
        return None

    def process(self, method, sample, *, force_cut=False):
        return algorithm_call(self.pipelines[method], method, sample, force_cut=force_cut)


def phase_label(sample, frames_after_cut):
    if frames_after_cut < 5:
        return "cut_acquisition"
    foreground = getattr(sample, "foreground_gt", None)
    if foreground is not None and np.any(foreground):
        return "labelled_foreground_occlusion"
    return "steady"


def geometry_score(value, region_id, sample):
    score = geometry_truth_error(value, region_id, sample)
    if score is None:
        return None
    index = REGION_IDS.index(region_id)
    truth = sample.metadata["truth"]
    expected = LineGeometry(*truth["child_endpoints_px"][index], *truth["child_widths_px"][index])
    actual = LineGeometry(value["p0"], value["p1"], value["width0"], value["width1"]).aligned_to(expected)
    residual = np.stack((actual.p0 - expected.p0, actual.p1 - expected.p1)) @ expected.normal
    return {**score, "signed_normal_bias_px": float(np.mean(residual)), "normal_endpoint_max_px": float(np.max(np.abs(residual)))}


def capture_events(rows, method, *, normal_limit=1., angle_limit=.2, sustained_frames=3):
    """GT-only acquisition; report both first stable frame and confirmation."""
    events, active = [], {}
    for row in rows:
        if row["phase"] != "live" or row["failed"]:
            active = {}
            continue
        if row["frames_after_cut"] == 0:
            active = {}
            if row["has_pixel_truth"]:
                for region in row["methods"][method]["regions"]:
                    if region["bbox"] is not None:
                        item = {"scene_id": row["scene_id"], "region_id": region["region_id"],
                                "start_index": row["index"], "start_timestamp_ms": row["timestamp_ms"],
                                "captured": False, "first_stable_delay_ms": None, "confirmation_delay_ms": None,
                                "run": 0, "run_start": None}
                        events.append(item)
                        active[region["region_id"]] = item
        for region in row["methods"][method]["regions"]:
            item = active.get(region["region_id"])
            if item is None or item["captured"]:
                continue
            error = region["geometry_truth"]
            good = error is not None and error["normal_endpoint_mae_px"] <= normal_limit and error["angle_error_degrees"] <= angle_limit
            if good:
                if item["run"] == 0:
                    item["run_start"] = row["timestamp_ms"]
                item["run"] += 1
                if item["run"] >= sustained_frames:
                    item.update(captured=True, first_stable_delay_ms=item["run_start"] - item["start_timestamp_ms"],
                                confirmation_delay_ms=row["timestamp_ms"] - item["start_timestamp_ms"])
            else:
                item["run"], item["run_start"] = 0, None
    return [{k: v for k, v in item.items() if k not in ("run", "run_start")} for item in events]


def method_summary(rows, method):
    live = [r["methods"][method] for r in rows if r["phase"] == "live" and not r["failed"]]
    regions = [region for r in live for region in r["regions"] if region["bbox"] is not None]
    truth = [r["metrics"]["ground_truth"] for r in live if r["metrics"]["ground_truth"] is not None]
    gt = None
    if truth:
        gt = {k: float(sum(r[k] for r in truth)) for k in truth[0] if k.endswith(("_mass", "_pixels"))}
        for name in ("paint", "foreground"):
            gt[name + "_intrusion_ratio"] = gt[name + "_intrusion_mass"] / gt[name + "_ad_mass"] if gt[name + "_ad_mass"] else None
        for name in ("missing_paint", "unpainted_target", "pale_soil", "outside_expected_footprint", "total_nonpaint"):
            gt[name + "_blocked_ratio"] = gt[name + "_blocked_mass"] / gt[name + "_ad_mass"] if gt[name + "_ad_mass"] else None
            gt[name + "_equivalent_blocked_pixels_per_frame"] = gt[name + "_equivalent_blocked_pixels"] / len(truth)
    scored = [r["geometry_truth"] for r in regions if r["geometry_truth"] is not None]
    short = [r for r in regions if r["short_missing_observation"]]
    return {"live_frames": len(live), "process_ms": _statistics([r["process_ms"] for r in live]),
        "compose_ms": _statistics([r["compose_ms"] for r in live]), "ground_truth": gt,
        "alpha_change": _statistics([r["temporal"]["alpha_l1_over_union_mass"] for r in live]),
        "composite_change": _statistics([r["temporal"]["composite_mae_in_ad_overlap"] for r in live]),
        "temporal_missing_pairs": sum(r["temporal"]["missing_output"] for r in live),
        "missing_targets": sum(r["missing_alpha"] for r in regions),
        "normal_position_change_px": _statistics([r["temporal_geometry"]["normal_endpoint_mae_px"] for r in regions]),
        "angle_change_degrees": _statistics([r["temporal_geometry"]["angle_change_degrees"] for r in regions]),
        "projected_width_difference_px": _statistics([r["projected_width_max_abs_difference_px"] for r in regions]),
        "truth_normal_error_px": _statistics([r["normal_endpoint_mae_px"] for r in scored]),
        "truth_normal_signed_bias_px": _statistics([r["signed_normal_bias_px"] for r in scored]),
        "truth_angle_error_degrees": _statistics([r["angle_error_degrees"] for r in scored]),
        "observation_used_count": sum(r["diagnostics"].get("protection", {}).get("observation_used", False) for r in regions),
        "short_missing_observation_count": len(short),
        "short_missing_normal_change_px": _statistics([r["temporal_geometry"]["normal_endpoint_mae_px"] for r in short]),
        "capture_events": capture_events(rows, method)}


def summary(rows, methods):
    return {"frames": len(rows), "warmup_frames": sum(r["phase"] == "warmup" for r in rows),
        "live_frames": sum(r["phase"] == "live" for r in rows), "failed_frames": sum(r["failed"] for r in rows),
        "cached_frames": sum("arrays" in r["artifacts"] for r in rows),
        "methods": {m: method_summary(rows, m) for m in methods},
        "shared_phase_metrics": {phase: {m: method_summary([r for r in rows if r.get("evaluation_phase") == phase], m) for m in methods}
                                 for phase in ("steady", "labelled_foreground_occlusion", "cut_acquisition")}}


def sheet(image, ad, composites, alphas, methods, panel=(280, 180)):
    upper = [("Original", image)] + [(m, composites[m]) for m in methods]
    lower = [("Shared advertisement", ad)] + [(m + " alpha", cv2.applyColorMap(np.rint(alphas[m] * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)) for m in methods]
    return np.vstack([np.hstack([_label(_panel(v, *panel), k) for k, v in line]) for line in (upper, lower)])


def save_checkpoint(output, payload, reason, methods):
    row, image, arrays = payload
    row.setdefault("selection_reasons", [])
    if reason not in row["selection_reasons"]:
        row["selection_reasons"].append(reason)
    if row["artifacts"].get("arrays"):
        return
    folder = output / "frames" / f'{row["index"]:05d}'
    _write_image(folder / "input.png", image)
    np.savez_compressed(folder / "arrays.npz", **arrays)
    row["artifacts"].update(input=f'frames/{row["index"]:05d}/input.png', arrays=f'frames/{row["index"]:05d}/arrays.npz')
    row.update(input_png_sha256=sha256(folder / "input.png"), npz_sha256=sha256(folder / "arrays.npz"))
    alphas = {m: arrays["alpha__" + m] for m in methods}
    composites = {m: composite_ad(image, arrays["ad_bgr"], arrays["ad_alpha"], alphas[m], arrays["foreground_alpha"])[0] for m in methods}
    _write_image(folder / "comparison.jpg", sheet(image, arrays["ad_bgr"], composites, alphas, methods))
    row["artifacts"]["comparison"] = f'frames/{row["index"]:05d}/comparison.jpg'
    for index, target in enumerate(REGION_IDS):
        boxes = [r["bbox"] for m in methods for r in row["methods"][m]["regions"] if r["region_id"] == target and r["bbox"] is not None]
        if not boxes:
            continue
        x0, y0 = np.min(np.array(boxes)[:, :2], axis=0)
        x1, y1 = np.max(np.array(boxes)[:, 2:], axis=0)
        crops = sheet(image[y0:y1, x0:x1], arrays["ad_bgr"][y0:y1, x0:x1],
            {m: v[y0:y1, x0:x1] for m, v in composites.items()}, {m: v[y0:y1, x0:x1] for m, v in alphas.items()}, methods,
            panel=(320, min(420, max(240, y1 - y0))))
        _write_image(folder / f'region_{index}.jpg', crops)
        row["artifacts"][f'region_{index}_comparison'] = f'frames/{row["index"]:05d}/region_{index}.jpg'


def run_dataset(name, samples, output, *, methods=DEFAULT_METHODS, pipeline_factory=factory,
                fps=30., fallback_width=.12, save_every=15, make_video=True, primary_method=None):
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Refusing to overwrite comparison evidence")
    output.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    runtime = runtime_metadata()
    methods = tuple(methods)
    primary_method = primary_method or ("profile_adaptive" if "profile_adaptive" in methods else methods[-1])
    if primary_method not in methods:
        raise ValueError("Primary method must be an evaluated method")
    algorithms = SessionAlgorithms(methods, pipeline_factory=pipeline_factory, fallback_width=fallback_width)
    rows, last_payload, worst_payload, worst = [], None, None, -1.
    previous_outputs, previous_geometry = {}, {}
    scene, since_cut, live_index, failed_previous = None, 0, 0, False
    ad_scene, video = SceneAdvertisement(), None
    try:
        for index, sample in enumerate(samples):
            new_scene = scene != sample.scene_id
            if new_scene:
                for payload, reason in ((last_payload, "last live frame"), (worst_payload, "largest primary-method GT intrusion")):
                    if payload is not None:
                        save_checkpoint(output, payload, reason, methods)
                last_payload = worst_payload = None
                worst, live_index = -1., 0
                previous_outputs, previous_geometry = {}, {}
                ad_scene = SceneAdvertisement()
            scene = sample.scene_id
            image = sample.image
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            row = {"index": index, "scene_id": sample.scene_id, "frame_id": sample.frame_id,
                   "timestamp_ms": sample.timestamp_ms, "phase": sample.phase, "force_cut": sample.force_cut,
                   "decoded_bgr_sha256": digest, "image_size": [image.shape[1], image.shape[0]],
                   "metadata": sample.metadata, "motion_h": sample.motion_h,
                   "priors": sample.priors, "parent_priors": sample.parent_priors,
                   "world_to_image": sample.world_to_image, "segments_world": sample.segments_world,
                   "parent_segments_world": sample.parent_segments_world,
                   "width_session_id": str(sample.metadata.get("width_session_id", scene)),
                   "has_pixel_truth": sample.paint_gt is not None, "methods": {}, "artifacts": {}, "failed": False}
            try:
                warmup = algorithms.prepare(sample)
                if sample.phase == "warmup":
                    row["warmup"] = warmup
                    previous_outputs, previous_geometry = {}, {}
                    since_cut = 0
                else:
                    cut = new_scene or sample.force_cut or failed_previous or live_index == 0
                    since_cut = 0 if cut else since_cut + 1
                    row.update(frames_after_cut=since_cut, evaluation_phase=phase_label(sample, since_cut))
                    if cut:
                        previous_outputs, previous_geometry = {}, {}
                    shift = live_index % len(methods)
                    order = methods[shift:] + methods[:shift]
                    row["execution_order"] = list(order)
                    results, alphas = {}, {}
                    for method in order:
                        started = perf_counter()
                        results[method] = algorithms.process(method, sample, force_cut=failed_previous)
                        elapsed = (perf_counter() - started) * 1000.
                        alphas[method], regions = compose_result(results[method], image.shape[:2], method)
                        row["methods"][method] = {"process_ms": elapsed, "regions": regions,
                            "diagnostics": results[method].diagnostics, "pipeline_timings_ms": results[method].timings_ms}
                    # Fixed method identity determines advertisement domain, not
                    # candidate output; all variants receive these same pixels.
                    ad_method = "protection_v1" if "protection_v1" in methods else "full_line_v1" if "full_line_v1" in methods else methods[0]
                    ad, ad_alpha = ad_scene.render(sample, results[ad_method].regions)
                    foreground = normalized_mask(sample.occlusion_mask, image.shape[:2])
                    valid = normalized_mask(sample.valid_mask, image.shape[:2], default=1.)
                    arrays = {"ad_bgr": ad, "ad_alpha": ad_alpha, "foreground_alpha": foreground, "valid_mask": valid}
                    for key in GT_FIELDS:
                        value = getattr(sample, key, None)
                        if value is not None:
                            arrays["gt__" + key] = np.asarray(value).copy()
                    composites, next_geometry = {}, {}
                    for method in methods:
                        started = perf_counter()
                        composite, effective = composite_ad(image, ad, ad_alpha, alphas[method], foreground)
                        values = row["methods"][method]
                        current = {"alpha": alphas[method], "composite": composite, "original": image, "ad_alpha": ad_alpha, "valid": valid}
                        values.update(compose_ms=(perf_counter() - started) * 1000.,
                            composite_sha256=hashlib.sha256(composite.tobytes()).hexdigest(),
                            effective_alpha_sha256=hashlib.sha256(effective.tobytes()).hexdigest(),
                            metrics=protection_metrics(alphas[method], effective, ad_alpha, image, composite, sample),
                            temporal=aligned_output_metrics(previous_outputs.get(method), current, None if cut else sample.motion_h))
                        for region in values["regions"]:
                            key = method, region["region_id"]
                            region["geometry_truth"] = geometry_score(region["geometry"], region["region_id"], sample)
                            region["temporal_geometry"] = geometry_changes(previous_geometry.get(key), region["geometry"], None if cut else sample.motion_h)
                            detail = region["diagnostics"].get("protection", {})
                            age = detail.get("observation_age_ms")
                            region["short_missing_observation"] = bool(not detail.get("observation_used", False) and age is not None and 0 < age <= 250.)
                            next_geometry[key] = region["geometry"]
                        arrays["alpha__" + method] = alphas[method]
                        composites[method], previous_outputs[method] = composite, current
                    previous_geometry = next_geometry
                    payload = row, image.copy(), arrays
                    if live_index % save_every == 0 or cut:
                        save_checkpoint(output, payload, "first / periodic / cut", methods)
                    selected = row["methods"][primary_method]["metrics"]["ground_truth"]
                    score = None if selected is None else selected["paint_intrusion_ratio"]
                    if score is not None and score > worst:
                        worst, worst_payload = score, payload
                    last_payload = payload
                    live_index += 1
                    if make_video:
                        if video is None:
                            video = cv2.VideoWriter(str(output / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1680, 720))
                            if not video.isOpened():
                                raise RuntimeError("Cannot create comparison video")
                        video.write(_panel(sheet(image, ad, composites, alphas, methods), 1680, 720))
                if hashlib.sha256(image.tobytes()).hexdigest() != digest:
                    raise ValueError("Algorithm mutated shared input pixels")
                failed_previous = False
            except Exception as error:
                row.update(failed=True, error_type=type(error).__name__, error=str(error))
                previous_outputs, previous_geometry = {}, {}
                failed_previous = True
                ad_scene.scene = None
            rows.append(row)
        for payload, reason in ((last_payload, "last live frame"), (worst_payload, "largest primary-method GT intrusion")):
            if payload is not None:
                save_checkpoint(output, payload, reason, methods)
    finally:
        if video is not None:
            video.release()
    if not rows:
        raise ValueError("No input frames")
    final_hashes = source_hashes()
    if final_hashes != hashes:
        raise RuntimeError("Execution sources changed during replay")
    rows = _jsonable(rows)
    for row in rows:
        _write_json(output / "frames" / f'{row["index"]:05d}' / "result.json", row)
    report = _jsonable({"schema_version": "refined-comparison-v1", "dataset": name,
        "created_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": hashes,
        "source_sha256_at_end": final_hashes, "methods": methods, "primary_method": primary_method, "fps_for_playback": fps,
        "runtime": runtime, "opencv_version": cv2.__version__, "numpy_version": np.__version__,
        "platform": platform.platform(), "opencv_threads": cv2.getNumThreads(), "width_profiles": algorithms.profiles, "frames": rows,
        "summary": summary(rows, methods), "capture_definition": {"normal_mae_limit_px": 1., "angle_limit_degrees": .2,
            "sustained_frames": 3, "gt_only": True, "cut_acquisition_phase_frames": 5},
        "notes": ["Historical protection_v1 and full_line_v1 are self-contained frozen packages; full_line_v1 live code loads the same frozen width profile as all new full-line variants.",
            "Width warmup/freeze/profile loading is separate from live processing. Methods independently execute and rotate order; TS estimates motion separately per instance.",
            "TS adjacent calibration H is only a same-annotation temporal proxy, not independent motion ground truth; coordinate widths are normalized chart units.",
            "GT is synthetic evaluation-only. Seven crops have parent=child and no physical/pixel ground truth. No paint is invented in damaged regions.",
            "Short missing observation statistics are conditional on each method's missing-observation age <=250ms, not a shared accuracy cohort.",
            "Cached arrays omit redundant composites/effective alpha: exact reconstruction is checked against saved pixel SHA. Uncached frames retain metrics and hashes.",
            "Offline live_process excludes compositing/scoring/IO. The separate refined E2E script measures CPU segmentation, IPC, three local ROI uploads and synchronized renderer output."]})
    _write_json(output / "report.json", report)
    render_review(output, report)
    return report


def render_review(output, report):
    folder = output / "review"
    folder.mkdir(parents=True, exist_ok=True)
    sections = []
    for row in report["frames"]:
        if row["failed"]:
            sections.append(f'<p>{row["index"]}: {html.escape(row["error"])}</p>')
        elif row["artifacts"].get("comparison"):
            media = ''.join(f'<img loading="lazy" src="../{html.escape(path, quote=True)}">' for key, path in row["artifacts"].items() if key == "comparison" or key.endswith("_comparison"))
            sections.append(f'<section><h2>{row["index"]} {html.escape(row["scene_id"])}</h2>{media}</section>')
    video = '<video controls src="../comparison.mp4"></video>' if (output / "comparison.mp4").is_file() else ''
    body = f'<!doctype html><meta charset="utf-8"><style>body{{font:16px system-ui;background:#17191d;color:#eee;margin:25px}}img,video{{max-width:100%}}a{{color:#8cf}}section{{border-top:1px solid #777}}</style><h1>{html.escape(report["dataset"])}</h1><p>原图；' + '；'.join(report["methods"]) + f'</p><p>同宽度配置、独立逐帧处理。真实图片无像素真值；只对合成真值报告侵线与草槽。</p><a href="../report.json">完整数字与来源</a>{video}' + ''.join(sections)
    (folder / "index.html").write_text(body, encoding="utf-8", newline="\n")
    (output / "index.html").write_text('<!doctype html><a href="review/index.html">Comparison</a>', encoding="utf-8", newline="\n")


def main(argv=None):
    from experiments.scenes.full_line_scenes import FULL_LINE_CASES, iter_full_line_sequence, iter_real_full_line_frames, iter_seven_full_line_frames
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/refined_release")
    parser.add_argument("--suites", nargs="+", choices=("seven", "derived", "real", "synthetic"), default=["seven", "derived", "real", "synthetic"])
    parser.add_argument("--methods", nargs="+", choices=METHOD_OPTIONS, default=DEFAULT_METHODS)
    parser.add_argument("--primary-method", choices=METHOD_OPTIONS, help="Candidate whose worst GT intrusion frame is cached; defaults to profile_adaptive when evaluated")
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--live-frames", type=int, default=30)
    parser.add_argument("--real-warmup-frames", type=int, default=10)
    parser.add_argument("--cases", nargs="+", choices=FULL_LINE_CASES, default=FULL_LINE_CASES)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--save-every", type=int, default=15)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--real-manifest", type=Path, default=ROOT / "data/calibrated_demo/ts_worldcup.json")
    args = parser.parse_args(argv)
    if args.live_frames < 1 or args.warmup_frames < 0 or args.save_every < 1 or args.fps <= 0:
        parser.error("Invalid frame counts/fps/cache interval")
    cv2.setNumThreads(1)
    jobs = []
    if "seven" in args.suites:
        jobs.append(("seven_static", iter_seven_full_line_frames(derived=False), 2.))
    if "derived" in args.suites:
        jobs.append(("seven_derived", iter_seven_full_line_frames(warmup_frames=args.warmup_frames, live_frames=args.live_frames, fps=args.fps, seed=args.seed), args.fps))
    if "real" in args.suites:
        jobs.append(("ts_worldcup", iter_real_full_line_frames(args.real_manifest, warmup_frames=args.real_warmup_frames), 25.))
    if "synthetic" in args.suites:
        jobs += [("synthetic_" + case, iter_full_line_sequence(case, warmup_frames=args.warmup_frames, live_frames=args.live_frames,
                  shape=(args.height, args.width), fps=args.fps, seed=args.seed), args.fps) for case in args.cases]
    summaries = []
    for name, samples, fps in jobs:
        result = run_dataset(name, samples, args.output / name, methods=args.methods, fps=fps, save_every=args.save_every, make_video=not args.no_video, primary_method=args.primary_method)
        summaries.append({"dataset": name, **result["summary"]})
        print(json.dumps({"dataset": name, "failed": result["summary"]["failed_frames"], "process_ms": {m: v["process_ms"] for m, v in result["summary"]["methods"].items()}}, indent=2), flush=True)
    _write_json(args.output / "summary.json", summaries)
    return int(any(row["failed_frames"] for row in summaries))
