"""CPU OpenCV STD-LSD versus optional CUDA STD-LSD, geometry-only replay.

Calls include local ROI sampling, LSD, evidence filtering, weighted SVD and the
existing strict independent child correction. There is no protection raster,
advertisement rendering, camera estimation, decoding or source generation in
the timed interval. Raw parent fits are compared separately so bounded child
correction cannot hide a detector regression. No CUDA-to-CPU fallback is used.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
from itertools import chain, islice
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluation.evaluate_refined import runtime_metadata
from experiments.evaluation.evaluate_strict_band import projected_inputs, input_fingerprint
from experiments.scenes.full_line_scenes import (
    FULL_LINE_CASES, iter_full_line_sequence, iter_real_full_line_frames,
    iter_seven_full_line_frames)
from scripts.benchmarks.benchmark_realtime import canonical, execution_sources, file_hash, jsonable
from white_line.block_lsd import observe_full_line
from white_line.full_line import FullLineSegmenter, _contained
from white_line.observation_preprocessing import prepare_local_observation_frame
from white_line.observations import LineGeometry
from white_line.protection_core import regions_from_priors


def statistics(values):
    values = np.asarray([v for v in values if v is not None], np.float64)
    if not values.size:
        return dict(count=0, mean=None, p50=None, p95=None, p99=None, max=None)
    return dict(count=len(values), mean=float(values.mean()),
        **{f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)},
        max=float(values.max()))


def geometry_array(geometry):
    if geometry is None:
        return None
    return np.r_[geometry.p0, geometry.p1, geometry.width0, geometry.width1]


def compare_geometry(cpu, candidate, *, position_tolerance_px, angle_tolerance_deg):
    before, after = geometry_array(cpu), geometry_array(candidate)
    if before is None or after is None:
        same = before is None and after is None
        return dict(availability_equal=same, cpu_fit_available=before is not None,
            candidate_fit_available=after is not None, numeric_exact=same,
            bitwise_exact=same, within_geometry_tolerance=same,
            endpoint_max_distance_px=None, midpoint_distance_px=None,
            endpoint_max_normal_distance_px=None, angle_difference_deg=None,
            widths_exact=same)
    if not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Non-finite geometry output")
    delta = np.stack((candidate.p0-cpu.p0, candidate.p1-cpu.p1))
    endpoint = float(np.linalg.norm(delta, axis=1).max())
    # atan2 avoids acos noise near identical unit directions. Endpoint identity
    # is retained: reversing a finite segment is not treated as exact.
    direction, other = cpu.direction, candidate.direction
    cross = float(direction[0]*other[1]-direction[1]*other[0])
    angle = abs(math.degrees(math.atan2(cross, float(direction @ other))))
    widths_exact = bool(np.array_equal(before[-2:], after[-2:]))
    return dict(availability_equal=True, cpu_fit_available=True, candidate_fit_available=True,
        numeric_exact=bool(np.array_equal(before, after)), bitwise_exact=before.tobytes()==after.tobytes(),
        within_geometry_tolerance=endpoint <= position_tolerance_px and angle <= angle_tolerance_deg and widths_exact,
        endpoint_max_distance_px=endpoint,
        midpoint_distance_px=float(np.linalg.norm(candidate.midpoint-cpu.midpoint)),
        endpoint_max_normal_distance_px=float(np.abs(delta @ cpu.normal).max()),
        angle_difference_deg=angle, widths_exact=widths_exact)


class GeometryOnlyEstimator:
    """Experimental wrapper over the same parent observer and child correction.

    No worker processes are created, so process_time covers all CPU work owned
    by this call. Independent mode has no previous-frame fit to mask differences.
    FullLineSegmenter.process/projected is intentionally not used: those public
    calls also allocate and rasterize alpha, outside this location-only scope.
    """
    def __init__(self, detector_backend, *, evidence_backend="python"):
        self.detector_backend = detector_backend
        self.core = FullLineSegmenter(estimate_motion=False, processing_mode="independent",
            observer_workers=1, independent_workers=0, observer_execution="thread",
            diagnostics_level="full", protection_policy="strict", raster_backend="python",
            observer_options=dict(backend=evidence_backend, lsd_backend=detector_backend,
                                  compute_uncertainty=False))

    def close(self):
        self.core.close()

    def process(self, sample, priors, parent_priors):
        started = perf_counter()
        prepared = prepare_local_observation_frame(sample.image, occlusion_mask=sample.occlusion_mask)
        padding = math.ceil(self.core.max_offset_px + 2)
        children = regions_from_priors(sample.image.shape, priors, padding=(padding, padding))
        parents = regions_from_priors(sample.image.shape, parent_priors, padding=(padding, padding))
        for parent, child in zip(parents, children):
            if child.endpoints is not None and (parent.endpoints is None or
                    not _contained(parent.endpoints, child.endpoints, tolerance=1e-3)):
                raise ValueError("Supplied child must be contained in its physical parent")
        parent_geometry = [None if parent.bbox is None else
            LineGeometry(*parent.endpoints, *parent.widths) for parent in parents]
        observations, observed_ms, process_info, wait_ms = self.core._observe_parents(
            sample.image, parent_geometry, prepared, sample.occlusion_mask, observe_full_line)
        if process_info is not None:
            raise RuntimeError("Geometry benchmark must not launch child processes")
        records = []
        correction_started = perf_counter()
        for parent, child, prior, observation in zip(parents, children, parent_geometry, observations):
            target = None if child.bbox is None else LineGeometry(*child.endpoints, *child.widths)
            corrected, detail = target, dict(observation_used=False, history_used=False)
            if target is not None and prior is not None and observation is not None:
                _, correction, detail = self.core._independent_correction(
                    prior, observation, target, sample.image.shape)
                endpoints = (np.c_[np.stack((target.p0, target.p1)), np.ones(2)] @ correction.T)[:, :2]
                corrected = LineGeometry(*endpoints, target.width0, target.width1)
            records.append(dict(region_id=parent.region_id, prior=prior, target=target,
                observation=observation, corrected=corrected, correction=detail))
        return dict(parents=records, timings_ms=dict(local_preparation=prepared.preparation_ms,
            block_observation=observed_ms, observer_resource_wait=wait_ms,
            child_correction=(perf_counter()-correction_started)*1000.,
            geometry_wrapper_total=(perf_counter()-started)*1000.))


def timed_call(estimator, sample, priors, parents, *, synchronize=None):
    # The detector returns host segments synchronously. The pre-fence isolates
    # previous GPU work and is outside the timer; the post-fence (inside) guards
    # future backend implementations that enqueue anything after host transfer.
    if synchronize is not None:
        synchronize()
    cpu_started, started = process_time(), perf_counter()
    result = estimator.process(sample, priors, parents)
    if synchronize is not None:
        synchronize()
    wall_ms, cpu_ms = (perf_counter()-started)*1000., (process_time()-cpu_started)*1000.
    return result, dict(synchronized_wall_ms=wall_ms, process_cpu_ms=cpu_ms,
        cpu_core_equivalents=cpu_ms/wall_ms if wall_ms else None)


def output_record(result):
    rows = []
    for parent in result["parents"]:
        observation = parent["observation"]
        rows.append(dict(region_id=parent["region_id"],
            supplied_parent=jsonable(geometry_array(parent["prior"])),
            supplied_target=jsonable(geometry_array(parent["target"])),
            raw_parent_fit=jsonable(geometry_array(None if observation is None else observation.geometry)),
            corrected_target=jsonable(geometry_array(parent["corrected"])),
            correction=jsonable(parent["correction"]),
            confidence=None if observation is None else observation.confidence,
            support=None if observation is None else observation.support,
            residual_px=None if observation is None else observation.residual_px,
            observation_diagnostics=None if observation is None else jsonable(observation.diagnostics)))
    return rows


def compare_outputs(cpu, candidate, args):
    rows = []
    for old, new in zip(cpu["parents"], candidate["parents"]):
        if old["region_id"] != new["region_id"]:
            raise ValueError("Region output identity changed")
        before, after = old["observation"], new["observation"]
        options = dict(position_tolerance_px=args.position_tolerance_px,
                       angle_tolerance_deg=args.angle_tolerance_deg)
        rows.append(dict(region_id=old["region_id"],
            raw_parent=compare_geometry(None if before is None else before.geometry,
                None if after is None else after.geometry, **options),
            corrected_target=compare_geometry(old["corrected"], new["corrected"], **options),
            observation_used_equal=old["correction"].get("observation_used", False)==
                                   new["correction"].get("observation_used", False)))
    return rows


def summarize(rows):
    valid = [row for row in rows if not row.get("error")]
    result = dict(input_frames=len(rows), successful_frames=len(valid),
                  failed_frames=len(rows)-len(valid), timing={}, position={})
    for method in ("cpu", "candidate"):
        values = [row["methods"][method] for row in valid]
        wall = sum(value["synchronized_wall_ms"] for value in values)
        cpu = sum(value["process_cpu_ms"] for value in values)
        result["timing"][method] = dict(
            synchronized_wall_ms=statistics([value["synchronized_wall_ms"] for value in values]),
            process_cpu_ms=statistics([value["process_cpu_ms"] for value in values]),
            cpu_core_equivalents=cpu/wall if wall else None,
            cpu_one_core_percent=100.*cpu/wall if wall else None,
            summed_wall_ms=wall, summed_process_cpu_ms=cpu,
            parent_fit_attempts=sum(parent["observation_diagnostics"] is not None for value in values for parent in value["outputs"]),
            failed_parent_fits=sum(parent["observation_diagnostics"] is not None and parent["raw_parent_fit"] is None
                                  for value in values for parent in value["outputs"]))
    for stage in ("raw_parent", "corrected_target"):
        comparisons = [parent[stage] for row in valid for parent in row["comparison"]]
        both = [value for value in comparisons if value["cpu_fit_available"] and value["candidate_fit_available"]]
        result["position"][stage] = dict(compared_slots=len(comparisons), both_available=len(both),
            both_missing=sum(not value["cpu_fit_available"] and not value["candidate_fit_available"] for value in comparisons),
            availability_mismatches=sum(not value["availability_equal"] for value in comparisons),
            numeric_exact_available=sum(value["numeric_exact"] for value in both),
            bitwise_exact_available=sum(value["bitwise_exact"] for value in both),
            within_tolerance_available=sum(value["within_geometry_tolerance"] for value in both),
            endpoint_max_distance_px=statistics([value["endpoint_max_distance_px"] for value in both]),
            endpoint_max_normal_distance_px=statistics([value["endpoint_max_normal_distance_px"] for value in both]),
            angle_difference_deg=statistics([value["angle_difference_deg"] for value in both]))
    return result


def datasets(args):
    if "seven" in args.suites:
        yield "seven_static", iter_seven_full_line_frames(derived=False)
    if "derived" in args.suites:
        yield "seven_derived", iter_seven_full_line_frames(warmup_frames=0,
            live_frames=args.live_frames, fps=args.fps, seed=args.seed)
    if "real" in args.suites:
        samples = iter_real_full_line_frames(args.real_manifest, warmup_frames=0)
        yield "ts_worldcup", islice(samples, args.real_limit) if args.real_limit else samples
    if "synthetic" in args.suites:
        for case in FULL_LINE_CASES:
            yield "synthetic_"+case, iter_full_line_sequence(case, warmup_frames=0,
                live_frames=args.live_frames, shape=(args.height, args.width), fps=args.fps, seed=args.seed)


def run_dataset(name, samples, destination, args, synchronize):
    destination.mkdir(parents=True, exist_ok=False)
    iterator = iter(samples)
    first = next(iterator, None)
    if first is None:
        raise ValueError("Empty dataset: "+name)
    cores, rows, startup = {}, [], {}
    try:
        priors, parents = projected_inputs(first, physical_width=args.physical_width)
        for method, backend in (("cpu", "opencv"), ("candidate", args.candidate)):
            started = perf_counter()
            cores[method] = GeometryOnlyEstimator(backend, evidence_backend=args.evidence_backend)
            for _ in range(args.warmup_calls):
                cores[method].process(first, priors, parents)
            if method == "candidate" and synchronize is not None:
                synchronize()
            startup[method] = (perf_counter()-started)*1000.
        with (destination/"frames.jsonl").open("w", encoding="utf-8", newline="\n") as output:
            for index, sample in enumerate(chain((first,), iterator)):
                priors, parents = projected_inputs(sample, physical_width=args.physical_width)
                fingerprint = input_fingerprint(sample, priors, parents)
                row = dict(index=index, scene_id=sample.scene_id, frame_id=sample.frame_id,
                    timestamp_ms=sample.timestamp_ms, image_shape=list(sample.image.shape),
                    input=fingerprint, input_geometry=jsonable(dict(priors=priors, parent_priors=parents)),
                    source_metadata=jsonable(sample.metadata),
                    occluded_input_pixels=int(np.count_nonzero(sample.occlusion_mask)) if sample.occlusion_mask is not None else 0,
                    execution_order=["cpu", "candidate"] if index%2==0 else ["candidate", "cpu"], methods={})
                results = {}
                try:
                    for method in row["execution_order"]:
                        results[method], measured = timed_call(cores[method], sample, priors, parents,
                            synchronize=synchronize if method=="candidate" else None)
                        row["methods"][method] = dict(**measured,
                            pipeline_ms=results[method]["timings_ms"], outputs=output_record(results[method]))
                        if input_fingerprint(sample, priors, parents) != fingerprint:
                            raise RuntimeError("Algorithm mutated shared input: "+method)
                    row["comparison"] = compare_outputs(results["cpu"], results["candidate"], args)
                except Exception as error:
                    row["error"] = dict(type=type(error).__name__, message=str(error))
                    output.write(canonical(row)+"\n"); output.flush()
                    raise
                output.write(canonical(row)+"\n")
                rows.append(row)
                if (index+1)%30==0:
                    output.flush()
                    print(canonical(dict(dataset=name, frames=index+1)), flush=True)
        report = dict(dataset=name, startup_and_unscored_warmup_ms=startup,
            summary=summarize(rows), frames_file="frames.jsonl", frames_sha256=file_hash(destination/"frames.jsonl"))
        (destination/"report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n", encoding="utf-8")
        return report
    finally:
        for core in cores.values():
            core.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", choices=("cuda", "opencv"), default="cuda",
                        help="opencv is a harness self-check only, never GPU evidence")
    parser.add_argument("--evidence-backend", choices=("python", "native", "auto"), default="python")
    parser.add_argument("--suites", nargs="+", choices=("seven", "derived", "real", "synthetic"),
                        default=["seven", "derived", "real", "synthetic"])
    parser.add_argument("--real-manifest", type=Path, default=ROOT/"data/calibrated_demo/ts_worldcup.json")
    parser.add_argument("--real-limit", type=int, default=0, help="0 means all cached real frames")
    parser.add_argument("--live-frames", type=int, default=30)
    parser.add_argument("--warmup-calls", type=int, default=3)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--physical-width", type=float, default=.12)
    parser.add_argument("--position-tolerance-px", type=float, default=.1)
    parser.add_argument("--angle-tolerance-deg", type=float, default=.02)
    parser.add_argument("--opencv-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite benchmark evidence")
    if (args.live_frames<1 or args.warmup_calls<0 or args.real_limit<0 or args.opencv_threads<1 or
            any(not math.isfinite(v) or v<0 for v in (args.position_tolerance_px, args.angle_tolerance_deg)) or
            not math.isfinite(args.physical_width) or args.physical_width<=0):
        raise ValueError("Invalid benchmark counts or tolerances")
    cv2.setNumThreads(args.opencv_threads)
    synchronize, backend = None, dict(candidate=args.candidate, gpu_executed=False)
    sources = execution_sources()
    args.output.mkdir(parents=True)
    report = dict(schema="cuda-lsd-geometry-comparison-v1", created_utc=datetime.now(timezone.utc).isoformat(),
        settings=jsonable(vars(args)), runtime=runtime_metadata(), logical_cpu_count=os.cpu_count(),
        source_sha256=sources, datasets={},
        contract=dict(scope="geometry-only experimental wrapper, not complete FullLineSegmenter.process latency",
            timed="input/endpoint validation, local sampling, LSD and CPU evidence/SVD, strict independent finite-child correction, post-call GPU completion fence",
            excluded="input generation/decode, camera/physical-width estimation, caller projection, startup/warmup, scoring/hashes/JSON, all alpha rasterization/rendering",
            cpu="process_time counts this process and all its CPU threads; no worker processes; summed CPU/summed wall is average logical-core equivalents, not total machine CPU utilization",
            gpu="detector returns host segments synchronously; pre-call fence outside and post-call fence inside measured intervals",
            image_motion="independent mode has no temporal history; no internal or external motion estimation is timed",
            position="raw parent fits and bounded corrected child positions compared separately; tolerances are prespecified benchmark thresholds, not semantic accuracy guarantees",
            widths="caller supplies fixed nominal .12 world units by default for calibrated fixtures; photos supply archived pixel widths; real world dimensions are not measured paint-width truth",
            real_data="cached annotated frames, no new downloads; absent real foreground labels remain absent; derived photo/synthetic occlusion explicitly labelled",
            unavailable_cuda="fail explicitly; no CPU fallback or automatic algorithm substitution"))
    try:
        if args.candidate=="cuda":
            module = importlib.import_module("white_line._cuda_lsd")
            started = perf_counter()
            detector = module.get_detector()
            synchronize = detector.synchronize
            synchronize()
            backend.update(gpu_executed=True, initialization_ms=(perf_counter()-started)*1000.,
                module_path=str(Path(module.__file__).resolve()), module_sha256=file_hash(module.__file__))
            if hasattr(module, "backend_status"):
                backend["status"] = jsonable(module.backend_status())
        report["backend"] = backend
        (args.output/"execution_start.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n", encoding="utf-8")
        for name, samples in datasets(args):
            item = run_dataset(name, samples, args.output/name, args, synchronize)
            report["datasets"][name] = dict(report_path=name+"/report.json",
                report_sha256=file_hash(args.output/name/"report.json"), summary=item["summary"])
            if execution_sources()!=sources:
                raise RuntimeError("Execution source changed during benchmark")
        report["source_sha256_at_end"] = execution_sources()
        report["status"] = "completed_selfcheck" if args.candidate=="opencv" else "completed_comparison"
    except Exception as error:
        report.update(status="failed", backend=backend, error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        (args.output/"report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__=="__main__":
    main()
