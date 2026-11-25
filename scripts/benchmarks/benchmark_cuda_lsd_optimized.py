"""Geometry-backend replay, with separate profiling and aggregate CPU passes.

The archived CPU/CUDA runner remains unchanged. Formal timings use no optional
CUDA profiling events. Each regenerated input must match the archived bytes and
projected geometry before any method sees it. Profile and CPU-window modes write
different reports and cannot be merged into formal latency samples.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import importlib
from itertools import chain, combinations
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
from types import SimpleNamespace

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks import benchmark_cuda_lsd as original
from scripts.benchmarks.benchmark_realtime import canonical, execution_sources, file_hash, jsonable
from scripts.benchmarks.benchmark_synchronous_ordering import packet_from_sample
from white_line.projected_regions import REGION_IDS

METHOD_BACKENDS = {"cpu": "opencv", "cuda": "cuda", "cuda_optimized": "cuda_optimized",
                   "cuda_parallel": "cuda_parallel", "torch_parallel": "torch_parallel"}
DEFAULT_METHODS = ("cpu", "cuda", "cuda_optimized")
PAIRS = tuple(combinations(METHOD_BACKENDS, 2))
PARALLEL_MODULES = {"cuda_parallel": "white_line._cuda_parallel", "torch_parallel": "white_line._torch_parallel"}
STABLE_OUTPUT_FIELDS = ("region_id", "supplied_parent", "supplied_target", "raw_parent_fit",
    "corrected_target", "correction", "confidence", "support", "residual_px")


def selected_pairs(methods):
    return [pair for pair in PAIRS if all(method in methods for method in pair)]


def geometry_input(sample):
    """Only image/mask reach the timed wrapper; evaluation metadata stays outside."""
    return SimpleNamespace(image=sample.image, occlusion_mask=sample.occlusion_mask)


def synthetic_truth_errors(sample, result):
    """Independent generated truth, evaluated after inference and its timers."""
    if sample.metadata.get("kind")!="synthetic" or "truth" not in sample.metadata:
        return None
    truth = sample.metadata["truth"]
    rows = []
    for parent in result["parents"]:
        index = REGION_IDS.index(parent["region_id"])
        observation = parent["observation"]
        stages = {}
        for stage, prefix, available, observed in (
                ("raw_parent", "parent", parent["prior"] is not None,
                 None if observation is None else observation.geometry),
                ("corrected_target", "child", parent["target"] is not None, parent["corrected"])):
            if not available:
                stages[stage] = dict(applicable=False, fit_available=False)
                continue
            expected = original.LineGeometry(*truth[prefix+"_endpoints_px"][index],
                                             *truth[prefix+"_widths_px"][index])
            comparison = original.compare_geometry(expected, observed,
                position_tolerance_px=float("inf"), angle_tolerance_deg=float("inf"))
            stages[stage] = dict(applicable=True, fit_available=observed is not None,
                **{key: comparison[key] for key in ("endpoint_max_distance_px", "midpoint_distance_px",
                    "endpoint_max_normal_distance_px", "angle_difference_deg")})
        rows.append(dict(region_id=parent["region_id"], **stages))
    return rows


def summarize_truth(rows, methods):
    report = {}
    for method in methods:
        available_rows = [row for row in rows if row["methods"][method].get("synthetic_truth_errors") is not None]
        stages = {}
        for stage in ("raw_parent", "corrected_target"):
            slots = [parent[stage] for row in available_rows
                     for parent in row["methods"][method]["synthetic_truth_errors"] if parent[stage]["applicable"]]
            fits = [slot for slot in slots if slot["fit_available"]]
            stages[stage] = dict(expected_visible_slots=len(slots), available_fits=len(fits),
                missing_fits=len(slots)-len(fits),
                missing_fit_rate=(len(slots)-len(fits))/len(slots) if slots else None,
                **{key: original.statistics([slot[key] for slot in fits]) for key in
                   ("endpoint_max_distance_px", "midpoint_distance_px", "endpoint_max_normal_distance_px", "angle_difference_deg")})
        report[method] = dict(scored_frames=len(available_rows), stages=stages,
            reference="independent generated physical-line endpoints; unavailable on photos and real broadcasts")
    return report


class ArchiveReference:
    """Verify archived report hashes and compare every supplied array fingerprint."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.report_path = self.root / "report.json"
        self.report = json.loads(self.report_path.read_text(encoding="utf-8"))
        self.hashes = {str(self.report_path): file_hash(self.report_path)}
        self.rows = {}

    def load_dataset(self, name):
        item = self.report["datasets"][name]
        report_path = self.root / item["report_path"]
        digest = file_hash(report_path)
        if digest != item["report_sha256"]:
            raise ValueError("Archived dataset report SHA changed: "+name)
        self.hashes[str(report_path)] = digest
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows_path = report_path.parent / report["frames_file"]
        digest = file_hash(rows_path)
        if digest != report["frames_sha256"]:
            raise ValueError("Archived frame log SHA changed: "+name)
        self.hashes[str(rows_path)] = digest
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
        self.rows[name] = rows
        return rows

    def verify_input(self, name, index, sample, priors, parents):
        reference = self.rows[name][index]
        current = dict(index=index, scene_id=sample.scene_id, frame_id=sample.frame_id,
            timestamp_ms=sample.timestamp_ms, image_shape=list(sample.image.shape),
            input=original.input_fingerprint(sample, priors, parents),
            input_geometry=jsonable(dict(priors=priors, parent_priors=parents)))
        for key, value in current.items():
            if value != reference[key]:
                raise ValueError(f"Input differs from archive: {name}/{index}/{key}")
        return current

    def verify_unchanged(self):
        changed = [path for path, digest in self.hashes.items() if file_hash(path) != digest]
        if changed:
            raise RuntimeError("Archived evidence changed during replay: "+str(changed))


def observation_stages(outputs):
    stages = {}
    for parent in outputs:
        observation = parent["observation_diagnostics"]
        if observation is not None:
            for key, value in observation.get("timings_ms", {}).items():
                stages[key] = stages.get(key, 0.) + float(value)
    return stages


def archive_output_comparison(outputs, reference_outputs):
    """Compare value fields only; execution timing/backend metadata may change."""
    if len(outputs) != len(reference_outputs):
        return dict(equal=False, differing_fields=["region_count"])
    differences = [str(index)+":"+key for index, (old, new) in enumerate(zip(reference_outputs, outputs))
                   for key in STABLE_OUTPUT_FIELDS if canonical(old[key]) != canonical(new[key])]
    return dict(equal=not differences, differing_fields=differences)


def method_summary(rows, method):
    values = [row["methods"][method] for row in rows if method in row.get("methods", {})]
    wall = sum(value["synchronized_wall_ms"] for value in values)
    cpu = sum(value["process_cpu_ms"] for value in values)
    result = dict(frames=len(values), synchronized_wall_ms=original.statistics([
        value["synchronized_wall_ms"] for value in values]), process_cpu_ms=original.statistics([
        value["process_cpu_ms"] for value in values]), summed_process_cpu_ms=cpu,
        process_cpu_ms_per_frame=cpu/len(values) if values else None,
        summed_wall_ms=wall, cpu_core_equivalents=cpu/wall if wall else None,
        cpu_one_core_percent=100.*cpu/wall if wall else None,
        frames_at_least_10ms=sum(value["synchronized_wall_ms"]>=10. for value in values),
        fraction_at_least_10ms=sum(value["synchronized_wall_ms"]>=10. for value in values)/len(values) if values else None,
        parent_fit_attempts=sum(parent["observation_diagnostics"] is not None for value in values for parent in value["outputs"]),
        failed_parent_fits=sum(parent["observation_diagnostics"] is not None and parent["raw_parent_fit"] is None
                              for value in values for parent in value["outputs"]))
    result["p95_below_10ms"] = (result["synchronized_wall_ms"]["p95"] < 10. if values else None)
    result["failed_parent_fit_rate"] = (result["failed_parent_fits"]/result["parent_fit_attempts"]
                                        if result["parent_fit_attempts"] else None)
    for source, label in (("pipeline_ms", "pipeline_stage_ms"), ("observation_stages_ms", "observer_sum_stage_ms")):
        keys = sorted({key for value in values for key in value[source]})
        result[label] = {key: original.statistics([value[source][key] for value in values if key in value[source]])
                         for key in keys}
    return result


def error_tail_rates(comparisons):
    """Agreement with the reference backend, not semantic paint accuracy.

    Error tails use only slots where both fits exist. Missing/new fits are
    reported explicitly with separate denominators so abstention cannot look
    like improved error. These fields also apply to non-CPU pairwise baselines.
    """
    both = [value for value in comparisons if value["cpu_fit_available"] and value["candidate_fit_available"]]
    reference_available = sum(value["cpu_fit_available"] for value in comparisons)
    candidate_available = sum(value["candidate_fit_available"] for value in comparisons)
    lost = sum(value["cpu_fit_available"] and not value["candidate_fit_available"] for value in comparisons)
    new = sum(not value["cpu_fit_available"] and value["candidate_fit_available"] for value in comparisons)
    report = dict(reference_available=reference_available, candidate_available=candidate_available,
        lost_reference_fits=lost, gained_candidate_fits=new,
        lost_reference_fit_rate=lost/reference_available if reference_available else None,
        candidate_only_fit_rate=new/candidate_available if candidate_available else None,
        jointly_available=len(both),
        within_declared_tolerance_rate=sum(value["within_geometry_tolerance"] for value in both)/len(both) if both else None,
        comparison="strictly greater than threshold; denominator is jointly available fits")
    for field, name, thresholds in (
            ("endpoint_max_distance_px", "endpoint_error_px", (.1, .25, .5, 1., 2., 4.)),
            ("angle_difference_deg", "angle_error_deg", (.02, .05, .1, .25, .5, 1.))):
        report[name] = {str(threshold): dict(
            count=sum(value[field]>threshold for value in both),
            fraction=sum(value[field]>threshold for value in both)/len(both) if both else None)
            for threshold in thresholds}
    return report


def supplied_visible_parent_count(row):
    if "supplied_visible_parent_count" in row:
        return row["supplied_visible_parent_count"]
    method = "cpu" if "cpu" in row["methods"] else next(iter(row["methods"]))
    return sum(parent["supplied_parent"] is not None for parent in row["methods"][method]["outputs"])


def decision_changes(rows, before, after):
    """Compare use of the fit and normalized rejection reasons on supplied parents."""
    lost = gained = compared = 0
    reasons = Counter()
    for row in rows:
        old_outputs = row["methods"][before]["outputs"]
        new_outputs = row["methods"][after]["outputs"]
        for old, new in zip(old_outputs, new_outputs, strict=True):
            if old["region_id"] != new["region_id"]:
                raise ValueError("Region output identity changed")
            if old["supplied_parent"] is None:
                continue
            compared += 1
            used_old = bool(old["correction"].get("observation_used", False))
            used_new = bool(new["correction"].get("observation_used", False))
            lost += int(used_old and not used_new)
            gained += int(used_new and not used_old)
            old_reason, new_reason = ("accepted" if item["raw_parent_fit"] is not None else
                (item["observation_diagnostics"] or {}).get("reason", "no_observation") for item in (old, new))
            if old_reason != new_reason:
                reasons[old_reason, new_reason] += 1
    return dict(compared_visible_parent_slots=compared, lost_observation_use=lost, gained_observation_use=gained,
        changed_reason_slots=sum(reasons.values()), reason_transitions=[
            dict(reference=a, candidate=b, slots=count) for (a, b), count in reasons.most_common()])


def summarize(rows, methods):
    valid = [row for row in rows if not row.get("error")]
    comparisons = {}
    for before, after in selected_pairs(methods):
        key = before+"_vs_"+after
        # Reuse the established geometry comparison summary without conflating
        # candidate identities or treating mutually absent fits as successful fits.
        pair_rows = [dict(methods={"cpu": row["methods"][before], "candidate": row["methods"][after]},
            comparison=row["comparisons"][key]) for row in valid]
        comparisons[key] = original.summarize(pair_rows)["position"]
        comparisons[key]["all_geometry_bitwise_exact_frames"] = sum(all(
            parent[stage]["bitwise_exact"] for parent in row["comparisons"][key]
            for stage in ("raw_parent", "corrected_target")) for row in valid)
        comparisons[key]["observation_decision_mismatches"] = sum(not parent["observation_used_equal"]
            for row in valid for parent in row["comparisons"][key])
        comparisons[key]["decision_changes"] = decision_changes(valid, before, after)
        for stage in ("raw_parent", "corrected_target"):
            comparisons[key][stage]["regression_tails"] = error_tail_rates([
                parent[stage] for row in valid for parent in row["comparisons"][key]])
    return dict(input_frames=len(rows), successful_frames=len(valid), failed_frames=len(rows)-len(valid),
        timing={method: method_summary(valid, method) for method in methods}, comparisons=comparisons,
        independent_synthetic_truth=summarize_truth(valid, methods),
        archived_value_equal_frames={method: sum(row["archive_outputs"].get(method, {}).get("equal", False)
            for row in valid) for method in methods if method in ("cpu", "cuda")})


def subsets(rows, methods):
    groups = {
        "all": rows,
        "supplied_occlusion_nonzero": [row for row in rows if row["occluded_input_pixels"] > 0],
        "no_supplied_occlusion": [row for row in rows if row["occluded_input_pixels"] == 0],
    }
    groups.update({f"supplied_visible_parents_{count}": [row for row in rows
        if supplied_visible_parent_count(row)==count] for count in range(4)})
    return {name: summarize(selected, methods) for name, selected in groups.items()}


def profile_summary(rows, methods):
    """Descriptive instrumented batch statistics; never formal call latency."""
    report = {}
    fields = ("batch_tiles", "h2d_bytes", "d2h_bytes", "host_staging_ms", "host_enqueue_ms",
              "host_wait_ms", "host_unpack_ms", "gpu_h2d_ms", "gpu_kernel_ms", "gpu_d2h_ms")
    for method in methods:
        batches = [batch for row in rows for batch in row["methods"][method].get("instrumented_detector_batches", [])]
        if not batches:
            continue
        phases = sorted({key for batch in batches for key in batch.get("kernel_phase_ms", {})})
        report[method] = dict(instrumented_batches=len(batches),
            stages={key: original.statistics([batch.get(key) for batch in batches]) for key in fields},
            kernel_phase_ms={key: original.statistics([batch.get("kernel_phase_ms", {}).get(key)
                for batch in batches]) for key in phases},
            phase_note="Optional kernel phases describe the backend's instrumented slowest tile; they are not additive whole-frame CPU or wall time.")
    return report


def profile_frame_summary(rows, methods):
    """Sum sequential batches per frame before computing latency percentiles."""
    summaries = {}
    fields = ("host_staging_ms", "host_enqueue_ms", "host_wait_ms", "host_unpack_ms",
              "gpu_h2d_ms", "gpu_kernel_ms", "gpu_d2h_ms", "growth_calls", "grown_pixels")
    for method in methods:
        by_frame = [row["methods"][method]["instrumented_detector_batches"] for row in rows
                    if "instrumented_detector_batches" in row["methods"][method]]
        if not by_frame:
            continue
        phases = sorted({key for batches in by_frame for batch in batches for key in batch.get("kernel_phase_ms", {})})
        available_fields = {key for batches in by_frame for batch in batches for key in batch}
        stages = {key: original.statistics([sum(batch.get(key, 0.) for batch in batches) for batches in by_frame])
                  for key in fields if key in available_fields}
        summaries[method] = dict(frames=len(by_frame),
            batches_per_frame=original.statistics(list(map(len, by_frame))), stages=stages,
            kernel_phase_ms={key: original.statistics([sum(batch.get("kernel_phase_ms", {}).get(key, 0.) for batch in batches)
                                                      for batches in by_frame]) for key in phases})
    return summaries


def make_cores(args, first, detectors):
    cores, startup = {}, {}
    priors, parents = original.projected_inputs(first, physical_width=args.physical_width)
    try:
        for method in args.methods:
            began = perf_counter()
            cores[method] = original.GeometryOnlyEstimator(METHOD_BACKENDS[method], evidence_backend=args.evidence_backend)
            for _ in range(args.warmup_calls):
                cores[method].process(geometry_input(first), priors, parents)
            if method in detectors:
                detectors[method].synchronize()
            startup[method] = (perf_counter()-began)*1000.
        return cores, startup
    except BaseException:
        for core in cores.values():
            core.close()
        raise


def run_replay(name, samples, destination, args, detectors, archive):
    destination.mkdir(parents=True, exist_ok=False)
    archived = archive.load_dataset(name)
    iterator = iter(samples)
    first = next(iterator, None)
    if first is None:
        raise ValueError("Empty dataset: "+name)
    cores, startup = make_cores(args, first, detectors)
    rows = []
    selected = None
    if args.mode == "profile" and args.profile_frames:
        # Always retain the complete supplied-occlusion subset, then evenly
        # spaced unmasked samples. In particular the 9 synthetic masked frames
        # cannot vanish from a small profiling sample.
        masked = {row["index"] for row in archived if row["occluded_input_pixels"] > 0}
        count = min(args.profile_frames, len(archived))
        evenly = {int(index*(len(archived)-1)/max(1, count-1)) for index in range(count)}
        selected = masked | evenly
    seen = 0
    try:
        with (destination/"frames.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for index, sample in enumerate(chain((first,), iterator)):
                seen += 1
                priors, parents = original.projected_inputs(sample, physical_width=args.physical_width)
                identity = archive.verify_input(name, index, sample, priors, parents)
                if selected is not None and index not in selected:
                    continue
                offset = len(rows)%len(args.methods)
                order = args.methods[offset:]+args.methods[:offset]
                row = dict(**identity, dataset=name, source_metadata=jsonable(sample.metadata),
                    occluded_input_pixels=archived[index]["occluded_input_pixels"],
                    execution_order=order, methods={}, comparisons={}, archive_outputs={})
                results = {}
                call_input = geometry_input(sample)
                try:
                    for method in order:
                        detector = detectors.get(method)
                        can_profile = detector is not None and callable(getattr(detector, "profile_batches", None))
                        context = detector.profile_batches() if args.mode=="profile" and can_profile else nullcontext(None)
                        with context as profile:
                            results[method], measured = original.timed_call(cores[method], call_input, priors, parents,
                                synchronize=None if detector is None else detector.synchronize)
                        outputs = original.output_record(results[method])
                        row["methods"][method] = dict(**measured, pipeline_ms=results[method]["timings_ms"],
                            observation_stages_ms=observation_stages(outputs), outputs=outputs,
                            synthetic_truth_errors=synthetic_truth_errors(sample, results[method]))
                        if profile is not None:
                            row["methods"][method]["instrumented_detector_batches"] = jsonable(profile)
                        elif args.mode=="profile":
                            row["methods"][method]["profiling_status"] = "cpu_not_instrumented" if detector is None else "backend_has_no_optional_profiler"
                        if method in ("cpu", "cuda"):
                            old_method = "cpu" if method=="cpu" else "candidate"
                            row["archive_outputs"][method] = archive_output_comparison(outputs,
                                archived[index]["methods"][old_method]["outputs"])
                        if original.input_fingerprint(sample, priors, parents) != identity["input"]:
                            raise RuntimeError("Algorithm mutated shared input: "+method)
                    for before, after in selected_pairs(args.methods):
                        row["comparisons"][before+"_vs_"+after] = original.compare_outputs(results[before], results[after], args)
                    visible_counts = {sum(parent["supplied_parent"] is not None for parent in value["outputs"])
                                      for value in row["methods"].values()}
                    if len(visible_counts)!=1:
                        raise RuntimeError("Backend changed supplied parent availability")
                    row["supplied_visible_parent_count"] = visible_counts.pop()
                except Exception as error:
                    row["error"] = dict(type=type(error).__name__, message=str(error))
                    stream.write(canonical(row)+"\n"); stream.flush()
                    raise
                stream.write(canonical(row)+"\n")
                rows.append(row)
                if len(rows)%30==0:
                    stream.flush()
                    print(canonical(dict(mode=args.mode, dataset=name, measured_frames=len(rows))), flush=True)
        if seen != len(archived):
            raise ValueError(f"Frame count differs from archive: {name}: {seen} vs {len(archived)}")
        report = dict(dataset=name, mode=args.mode, archive_inputs_checked=seen,
            measured_frames=len(rows), startup_and_unscored_warmup_ms=startup,
            instrumented_timing=args.mode=="profile", summaries=subsets(rows, args.methods),
            frames_file="frames.jsonl", frames_sha256=file_hash(destination/"frames.jsonl"))
        if args.mode=="profile":
            report["instrumented_detector_profile"] = profile_summary(rows, args.methods)
        (destination/"report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n", encoding="utf-8")
        return report, rows
    finally:
        for core in cores.values():
            core.close()


def run_cpu_windows(name, samples, destination, args, detectors, archive):
    """Long process CPU intervals; preload drops large evaluation truth arrays."""
    destination.mkdir(parents=True, exist_ok=False)
    archived = archive.load_dataset(name)
    packets = []
    for index, sample in enumerate(samples):
        packet = packet_from_sample(sample)
        priors, parents = original.projected_inputs(packet, physical_width=args.physical_width)
        archive.verify_input(name, index, packet, priors, parents)
        packets.append((packet, priors, parents))
    if len(packets) != len(archived) or not packets:
        raise ValueError("CPU-window frame count differs from archive")
    indices = [index for index, row in enumerate(archived)
               if not args.cpu_window_occluded_only or row["occluded_input_pixels"] > 0]
    selected = [packets[index] for index in indices]
    cores, startup = make_cores(args, selected[0][0], detectors) if selected else ({}, {})
    windows = []
    try:
        for repeat in range(args.cpu_window_repeats if selected else 0):
            offset = repeat%len(args.methods)
            order = args.methods[offset:]+args.methods[:offset]
            for method in order:
                detector = detectors.get(method)
                if detector is not None:
                    detector.synchronize()
                calls = [(geometry_input(packet), priors, parents) for packet, priors, parents in selected]
                call_count = len(calls)*args.cpu_window_passes
                results, timings = [None]*call_count, [None]*call_count
                cpu_started, started = process_time(), perf_counter()
                for pass_index in range(args.cpu_window_passes):
                    for index, (call_input, priors, parents) in enumerate(calls):
                        output_index = pass_index*len(calls)+index
                        began = perf_counter()
                        results[output_index] = cores[method].process(call_input, priors, parents)
                        if detector is not None:
                            detector.synchronize()
                        timings[output_index] = (perf_counter()-began)*1000.
                wall_ms, cpu_ms = (perf_counter()-started)*1000., (process_time()-cpu_started)*1000.
                for index, (packet, priors, parents) in zip(indices, selected):
                    archive.verify_input(name, index, packet, priors, parents)
                windows.append(dict(dataset=name, method=method, repeat=repeat, frames=call_count,
                    source_frames=len(selected), passes=args.cpu_window_passes,
                    process_cpu_ms=cpu_ms, process_cpu_ms_per_frame=cpu_ms/call_count,
                    whole_window_wall_ms=wall_ms, cpu_core_equivalents=cpu_ms/wall_ms,
                    cpu_one_core_percent=100.*cpu_ms/wall_ms,
                    synchronized_call_wall_ms=original.statistics(timings), wall_ms_by_frame=timings,
                    frames_at_least_10ms=sum(value>=10. for value in timings),
                    failed_parent_fits=sum(parent["observation"] is not None and parent["observation"].geometry is None
                                          for result in results for parent in result["parents"])))
                print(canonical({key: windows[-1][key] for key in ("dataset", "method", "repeat", "process_cpu_ms_per_frame")}), flush=True)
        report = dict(dataset=name, mode="cpu-window", archive_inputs_checked=len(packets), measured_indices=indices,
            startup_and_unscored_warmup_ms=startup, windows=windows,
            note="Contiguous process_time interval includes only calls, required GPU completion fences and small Python timer/list bookkeeping. Generation, projection, hashing, scoring and JSON are outside. CPU is aggregate across this process; no subprocesses.")
        (destination/"report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n", encoding="utf-8")
        return report
    finally:
        for core in cores.values():
            core.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("formal", "profile", "cpu-window"), default="formal")
    parser.add_argument("--methods", nargs="+", choices=tuple(METHOD_BACKENDS), default=list(DEFAULT_METHODS),
                        help="Add cuda_parallel and torch_parallel to compare the custom CUDA and built-in PyTorch profile algorithms")
    parser.add_argument("--reference-root", type=Path, default=ROOT/"outputs/cuda_std_lsd_geometry_blocking")
    parser.add_argument("--evidence-backend", choices=("python", "native", "auto"), default="python")
    parser.add_argument("--suites", nargs="+", choices=("seven", "derived", "real", "synthetic"),
                        default=["seven", "derived", "real", "synthetic"])
    parser.add_argument("--real-manifest", type=Path, default=ROOT/"data/calibrated_demo/ts_worldcup.json")
    parser.add_argument("--real-limit", type=int, default=0)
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
    parser.add_argument("--profile-frames", type=int, default=3,
                        help="Profile evenly spaced frames per dataset plus ALL masked frames; 0 profiles all")
    parser.add_argument("--cpu-window-repeats", type=int, default=3)
    parser.add_argument("--cpu-window-passes", type=int, default=1,
                        help="Replay preloaded source frames this many times inside each contiguous CPU interval")
    parser.add_argument("--cpu-window-occluded-only", action="store_true",
                        help="Measure CPU windows only on frames with a supplied nonempty mask")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite comparison evidence")
    if (len(set(args.methods))!=len(args.methods) or args.live_frames<1 or args.warmup_calls<0 or
            args.real_limit<0 or args.opencv_threads<1 or args.profile_frames<0 or args.cpu_window_repeats<1 or args.cpu_window_passes<1 or
            any(not math.isfinite(v) or v<0 for v in (args.position_tolerance_px, args.angle_tolerance_deg)) or
            not math.isfinite(args.physical_width) or args.physical_width<=0):
        raise ValueError("Invalid benchmark configuration")
    archive = ArchiveReference(args.reference_root)
    cv2.setNumThreads(args.opencv_threads)
    sources = execution_sources()
    args.output.mkdir(parents=True)
    report = dict(schema="cuda-lsd-optimized-comparison-v1", mode=args.mode,
        created_utc=datetime.now(timezone.utc).isoformat(), settings=jsonable(vars(args)),
        runtime=original.runtime_metadata(), logical_cpu_count=os.cpu_count(), source_sha256=sources,
        reference_report_sha256=file_hash(archive.report_path), reference_root=str(archive.root),
        backend={}, datasets={},
        contract=dict(scope="geometry-only wrapper; no alpha raster, renderer or camera estimation",
            methods="same inputs, projected widths and strict finite-child correction. STD routes share CPU evidence/SVD; cuda_parallel and torch_parallel implement profile sampling, parallel votes and robust line fitting",
            timed="local preparation, endpoint validation, ROI sampling, selected observation/fit algorithm, strict finite-child correction and completion fence",
            excluded="input generation/decode, caller geometry projection, warmup/startup, hashing/scoring/JSON, alpha and rendering",
            process_cpu="process_time is aggregate CPU across this process and its threads, not machine utilization; no child processes. Per-call Windows values can be quantized (~15.6ms); use separately labelled contiguous CPU-window averages to confirm absolute work",
            stages="existing observer counters are summed across parents; on STD routes LSD contains complete synchronous detector calls. Subtimers can overlap and are not an additive wall-time partition; GPU-native keys retain their own semantics",
            profile="profile mode enables optional CUDA events/phase instrumentation, records raw host/device batch stages, and is excluded from formal latency samples",
            stability="CPU agreement and independent synthetic truth are separate metrics; raw parent fits and bounded child corrections both checked, missing/new fits reported. Real/photo paint truth is unavailable; synthetic metadata is excluded from inference inputs and scored after timers",
            workload_strata="supplied_visible_parents_N counts externally supplied parents with a valid in-frame observation ROI, independent of whether fitting succeeds",
            archive="all regenerated image/mask/motion and projected-geometry fingerprints must match archived blocking-run inputs"))
    detectors, all_rows = {}, []
    try:
        if any(method!="cpu" for method in args.methods):
            for method in args.methods:
                if method=="cpu":
                    continue
                module = importlib.import_module(PARALLEL_MODULES.get(method, "white_line._cuda_lsd"))
                began = perf_counter()
                detector = module.get_detector(optimized=True) if method=="cuda_optimized" else module.get_detector()
                if method == 'torch_parallel':
                    detector.prepare((args.height, args.width, 3))
                detector.synchronize()
                detectors[method] = detector
                report["backend"][method] = dict(initialization_ms=(perf_counter()-began)*1000.,
                    optimized=method=="cuda_optimized", algorithm={"cuda_parallel": "gpu_native_parallel",
                        "torch_parallel": "pytorch_builtin_parallel"}.get(method, "std_lsd"),
                    module_path=str(Path(module.__file__).resolve()),
                    module_sha256=file_hash(module.__file__),
                    device_name=detector.torch.cuda.get_device_name(detector.device),
                    torch_version=str(detector.torch.__version__),
                    cuda_version=detector.torch.version.cuda,
                    capability=list(detector.torch.cuda.get_device_capability(detector.device)))
                can_profile = callable(getattr(detector, "profile_batches", None))
                report["backend"][method]["optional_profiling_available"] = can_profile
                report["backend"][method]["profiling_enabled"] = args.mode=="profile" and can_profile
        (args.output/"execution_start.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n", encoding="utf-8")
        for name, samples in original.datasets(args):
            if args.mode=="cpu-window":
                item = run_cpu_windows(name, samples, args.output/name, args, detectors, archive)
            else:
                item, rows = run_replay(name, samples, args.output/name, args, detectors, archive)
                all_rows.extend(rows)
            report["datasets"][name] = dict(report_path=name+"/report.json",
                report_sha256=file_hash(args.output/name/"report.json"),
                **({"summaries": item["summaries"]} if "summaries" in item else {"windows": item["windows"]}))
            if execution_sources()!=sources:
                raise RuntimeError("Execution source changed during replay")
        if args.mode!="cpu-window":
            groups = {"all_inputs": all_rows,
                "real_contiguous": [row for row in all_rows if row["dataset"]=="ts_worldcup"],
                "seven_original": [row for row in all_rows if row["dataset"]=="seven_static"],
                "seven_derived": [row for row in all_rows if row["dataset"]=="seven_derived"],
                "synthetic_1080p": [row for row in all_rows if row["dataset"].startswith("synthetic_")],
                "all_explicitly_occluded": [row for row in all_rows if row["occluded_input_pixels"]>0],
                "synthetic_occluded": [row for row in all_rows if row["dataset"].startswith("synthetic_") and row["occluded_input_pixels"]>0],
                "derived_occluded": [row for row in all_rows if row["dataset"]=="seven_derived" and row["occluded_input_pixels"]>0]}
            groups.update({f"supplied_visible_parents_{count}": [row for row in all_rows
                if supplied_visible_parent_count(row)==count] for count in range(4)})
            report["aggregate"] = {name: summarize(rows, args.methods) for name, rows in groups.items()}
            if args.mode=="profile":
                report["instrumented_detector_profile"] = profile_summary(all_rows, args.methods)
                report["instrumented_profile_by_frame"] = {
                    name: profile_frame_summary(rows, args.methods) for name, rows in groups.items()}
        archive.verify_unchanged()
        report.update(status="completed", source_sha256_at_end=execution_sources(), archive_file_sha256=archive.hashes)
    except Exception as error:
        report.update(status="failed", error=dict(type=type(error).__name__, message=str(error)))
        raise
    finally:
        (args.output/"report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__=="__main__":
    main()
