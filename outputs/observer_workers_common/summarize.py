"""Summarize paired observer-worker evidence without running any segmenter.

Only the standard library is used. Frames are streamed, and source reports,
recorded outputs, actual workload counters, route selection, worker allocation
and every latency sample are checked before writing a separate summary.
Run only after both benchmarks and their strict audit have finished.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
from statistics import fmean


PARENTS = ("center_midline", "left_penalty_front", "right_penalty_front")
COUNTERS = ("tiles", "block_count", "lsd_calls", "sampled_pixels", "pixel_count",
    "lsd_segments", "retained_edges", "candidate_samples", "deduplicated_samples",
    "native_tiles", "native_fallback_tiles", "paired_samples", "single_edge_samples",
    "duplicate_samples_removed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def relative_file(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path.is_file(), f"Invalid evidence file: {name}")
    return path


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered)-1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high]-ordered[low])*(position-low)


def statistics(values):
    return dict(count=len(values), mean=fmean(values) if values else None,
        p50=percentile(values, .5), p95=percentile(values, .95),
        p99=percentile(values, .99), min=min(values) if values else None,
        max=max(values) if values else None)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def close(actual, recorded, location):
    require(number(actual) and number(recorded)
        and math.isclose(actual, recorded, rel_tol=1e-10, abs_tol=1e-8),
        f"Recomputed latency disagrees at {location}: {actual} / {recorded}")


def rows(path, sha):
    with path.open("rb") as stream:
        for line in stream:
            sha.update(line)
            yield json.loads(line)


def workload_counts(work):
    require(isinstance(work, dict) and isinstance(work.get("parents"), dict), "Missing actual workload")
    result = {"totals": {}, "parents": {}}
    for location, record in [("totals", work.get("totals", {})), *work["parents"].items()]:
        target = result["totals"] if location == "totals" else result["parents"].setdefault(location, {})
        for key in COUNTERS:
            value = record.get(key)
            require(type(value) is int and value >= 0, f"Missing/noninteger workload {location}/{key}")
            target[key] = value
    return result


def slow_runs(sequences, values):
    runs, current = [], None
    for sequence, value in zip(sequences, values):
        if value >= 10.:
            if current is None:
                current = dict(start_input_seq=sequence, end_input_seq=sequence, frames=1)
                runs.append(current)
            else:
                current["end_input_seq"] = sequence
                current["frames"] += 1
        else:
            current = None
    longest = max(runs, key=lambda item: item["frames"]) if runs else None
    count = sum(item["frames"] for item in runs)
    return dict(threshold_ms=10., comparison=">=", order="source_input_seq",
        frames=len(values), slow_frames=count, slow_ratio=count/len(values) if values else None,
        run_count=len(runs), longest_run_frames=longest["frames"] if longest else 0,
        longest_run_start_input_seq=longest["start_input_seq"] if longest else None,
        longest_run_end_input_seq=longest["end_input_seq"] if longest else None,
        run_length_distribution=dict(Counter(str(item["frames"]) for item in runs)), runs=runs)


class Route:
    def __init__(self):
        self.sequences, self.wall = [], []
        self.metrics = defaultdict(list)
        self.observed, self.alpha_regions, self.granularity = Counter(), Counter(), Counter()
        self.worker_counts, self.worker_indices, self.worker_parents = Counter(), Counter(), Counter()
        self.parent_allocations, self.pids, self.lanes = Counter(), set(), Counter()
        self.worker_counts_by_index = defaultdict(Counter)
        self.maximum_worker_blocks, self.maximum_worker_pixels = [], []
        self.frame_load_patterns = Counter()
        self.workload_totals = Counter()
        self.workload_by_parent = defaultdict(Counter)
        self.stage_unknown_counts = Counter()

    def add_metrics(self, prefix, values, *, milliseconds_only=False):
        for key, value in values.items():
            if milliseconds_only and not key.endswith("_ms"):
                continue
            name = prefix+"/"+key
            if number(value):
                self.metrics[name].append(float(value))
            elif value is None:
                self.stage_unknown_counts[name] += 1

    def add(self, row, route, expected, configured_workers):
        sequence, measured = row["input_seq"], row[route]
        work = workload_counts(measured["workload"])
        actual = len(work["parents"])
        require(actual == expected == row["observed_parents"],
            f"Actual parent count differs: seq={sequence} {route} expected={expected} actual={actual}")
        require(row["source_metadata"]["expected_observed_parents"] == expected,
            "Recorded expected parent count differs from named view")
        self.observed[str(actual)] += 1
        self.sequences.append(sequence)
        self.wall.append(float(measured["call_wall_ms"]))
        self.add_metrics("caller", {"call_wall_ms": measured["call_wall_ms"],
            "core_total_ms": measured["core_total_ms"]})
        self.add_metrics("caller_partition", measured.get("stages_elapsed_ms", {}))
        self.add_metrics("observer_task_sum", measured.get("observer_task_elapsed_ms", {}))
        pipeline = measured.get("worker_pipeline") or {}
        self.add_metrics("worker_pipeline", {"core_total_ms": pipeline.get("core_total_ms")})
        self.add_metrics("worker_partition", pipeline.get("stages_elapsed_ms", {}))
        frame_process = measured.get("independent_process") or {}
        self.add_metrics("frame_process_nested", frame_process, milliseconds_only=True)
        lane = frame_process.get("lane_index")
        if lane is not None:
            self.lanes[str(lane)] += 1
        observers = frame_process.get("worker_process_observers") or {}
        granularity = observers.get("effective_granularity")
        require(granularity in ("parent", "tile_group"), "Missing actual observer granularity")
        require(granularity == ("tile_group" if expected == 1 else "parent"),
            "Auto route did not use expected single/dual parent granularity")
        self.granularity[granularity] += 1
        self.add_metrics("observer_process_nested", observers, milliseconds_only=True)
        workers = observers.get("workers", [])
        participating = {item["worker_index"] for item in workers}
        require(granularity != "tile_group" or len(workers) == len(participating),
            "Duplicate tile-group worker entries")
        require(all(type(index) is int and 0 <= index < configured_workers for index in participating),
            "Worker index outside configured pool")
        # This fixed input suite has enough single-parent blocks (N=8 or more)
        # to occupy every configured observer. It is an evidence check for this
        # experiment, not a general guarantee for arbitrary short single lines.
        require(len(participating) == (configured_workers if expected == 1 else min(expected, configured_workers)),
            "Actual participating worker count differs from configured scheduling")
        self.worker_counts[str(len(participating))] += 1
        frame_work = defaultdict(Counter)
        for item in workers:
            index = str(item["worker_index"])
            self.worker_indices[index] += 1
            self.pids.add(item["pid"])
            self.add_metrics("observer_worker_task_nested", item, milliseconds_only=True)
            self.add_metrics("observer_worker_"+index+"_task_nested", item, milliseconds_only=True)
            counts = self.worker_counts_by_index[index]
            for key in ("block_count", "group_count", "pixel_count", "lsd_calls", "candidate_count",
                    "complete_parent_count", "result_payload_bytes", "candidate_array_bytes"):
                if key in item:
                    require(type(item[key]) is int and item[key] >= 0, "Invalid worker work count")
                    counts[key] += item[key]
            if "parent_index" in item:
                parent = PARENTS[item["parent_index"]]
                require(parent in work["parents"], "Worker claims an unobserved parent")
                self.worker_parents[parent] += 1
                self.parent_allocations[parent+"->"+index] += 1
                # Parent workers return one whole-parent task rather than group counters.
                for key in ("block_count", "pixel_count", "lsd_calls"):
                    counts["whole_parent_"+key] += work["parents"][parent][key]
                    frame_work[index][key] += work["parents"][parent][key]
                frame_work[index]["parent_count"] += 1
            else:
                for key in ("block_count", "pixel_count", "lsd_calls", "group_count"):
                    require(type(item.get(key)) is int and item[key] >= 0,
                        "Missing actual tile-group worker load: "+key)
                    frame_work[index][key] += item[key]
        require(sum(item["block_count"] for item in frame_work.values()) == work["totals"]["block_count"]
            and sum(item["pixel_count"] for item in frame_work.values()) == work["totals"]["pixel_count"],
            "Per-frame worker allocation does not cover the complete observed workload")
        self.maximum_worker_blocks.append(max(item["block_count"] for item in frame_work.values()))
        self.maximum_worker_pixels.append(max(item["pixel_count"] for item in frame_work.values()))
        pattern = dict(effective_granularity=granularity,
            workers=[dict(worker_index=int(index), **dict(counts))
                for index, counts in sorted(frame_work.items(), key=lambda pair: int(pair[0]))])
        self.frame_load_patterns[canonical(pattern)] += 1
        for key, value in work["totals"].items():
            self.workload_totals[key] += value
        for parent, counts in work["parents"].items():
            self.workload_by_parent[parent].update(counts)
        output = row[route+"_outputs"]
        active_alpha = sum(item.get("arrays", {}).get("protection_alpha") is not None for item in output)
        require(active_alpha == expected,
            f"Protected target output count differs: seq={sequence} {route} expected={expected} actual={active_alpha}")
        self.alpha_regions[str(active_alpha)] += 1

    def finish(self, recorded):
        wall = statistics(self.wall)
        for key in ("mean", "p50", "p95", "p99", "min", "max"):
            if key in recorded["call_wall_ms"]:
                close(wall[key], recorded["call_wall_ms"][key], "call_wall_ms/"+key)
        slow = slow_runs(self.sequences, self.wall)
        require(slow["slow_frames"] == recorded["call_wall_at_or_above_10ms_frames"],
            "Recomputed slow-frame count differs")
        for key in ("slow_frames", "longest_run_frames", "run_count", "run_length_distribution",
                "longest_run_start_input_seq", "longest_run_end_input_seq"):
            require(slow[key] == recorded["slow_frames_10ms"][key], "Recomputed slow-run statistic differs: "+key)
        return dict(frames=len(self.wall), full_synchronous_call_ms=wall,
            deadline_10ms=slow, observed_parent_count_frames=dict(self.observed),
            active_protection_alpha_region_count_frames=dict(self.alpha_regions),
            effective_granularity_frames=dict(self.granularity),
            participating_observer_workers_per_frame=dict(self.worker_counts),
            worker_index_task_counts=dict(self.worker_indices),
            observer_worker_pids=sorted(self.pids), frame_lane_use=dict(self.lanes),
            parent_to_worker_index_task_counts=dict(self.parent_allocations),
            parent_task_counts=dict(self.worker_parents),
            worker_work_totals={key: dict(value) for key, value in self.worker_counts_by_index.items()},
            per_frame_maximum_worker_block_count=statistics(self.maximum_worker_blocks),
            per_frame_maximum_worker_pixel_count=statistics(self.maximum_worker_pixels),
            frame_load_allocation_patterns=[dict(frames=count, **json.loads(pattern))
                for pattern, count in self.frame_load_patterns.most_common()],
            actual_workload_totals=dict(self.workload_totals),
            actual_workload_by_parent={key: dict(value) for key, value in self.workload_by_parent.items()},
            nested_measurements={key: statistics(values) for key, values in sorted(self.metrics.items())},
            unavailable_metric_samples=dict(self.stage_unknown_counts))


def startup_summary(startup):
    result = {}
    for route, entry in startup.items():
        info = entry["info"]
        prep = info.get("input_preparation") or {}
        frame_workers = info.get("workers", [])
        result[route] = dict(wall_ms=entry.get("wall_ms"), process_startup_ms=info.get("startup_ms"),
            preparation_ms=prep.get("total_ms"), frame_shape=prep.get("frame_shape"),
            occlusion_dtype=prep.get("occlusion_dtype"),
            shared_buffer_bytes=prep.get("shared_buffer_bytes"),
            output_buffer_capacity_bytes=prep.get("output_buffer_capacity_bytes"),
            frame_worker_count=len(frame_workers), frame_worker_pids=[item["pid"] for item in frame_workers],
            observer_workers_per_frame_worker=[len((item.get("observers") or {}).get("workers", []))
                for item in frame_workers],
            observer_worker_count=sum(len((item.get("observers") or {}).get("workers", []))
                for item in frame_workers), no_image_preparation=prep.get("no_images"),
            preparation_frame_observations=prep.get("frame_observations"))
    return result


def load_run(root):
    root = root.resolve()
    report = read(root/"report.json")
    initial = read(root/"execution_start.json")
    require(report["status"] == "exact", "Benchmark output was not exact")
    require(report["source_sha256_at_start"] == report["source_sha256_at_end"]
        == initial["source_sha256_at_start"], "Run source fingerprints changed")
    require(report["summary"]["failed_frames"] == report["summary"]["dropped_frames"] == 0,
        "Run contains failed or dropped frames")
    return dict(root=root, report=report, sha256=digest(root/"report.json"),
        execution_start_sha256=digest(root/"execution_start.json"))


def dataset_file(run, name):
    descriptor = run["report"]["datasets"][name]
    path = relative_file(run["root"], descriptor["report_path"])
    require(digest(path) == descriptor["report_sha256"], "Dataset report hash differs: "+name)
    report = read(path)
    require(canonical(report["summary"]) == canonical(descriptor["summary"]), "Dataset summary differs")
    return report, relative_file(path.parent, report["frames_file"])


def summarize(root, before_name, after_name, audit_name, output):
    before, after = load_run(root/before_name), load_run(root/after_name)
    before_sources, after_sources = (run["report"]["source_sha256_at_start"] for run in (before, after))
    require(before_sources == after_sources, "Paired benchmark source fingerprints differ")
    native = {key: value["sha256"] for key, value in before["report"]["native_backend"]["files"].items()}
    require(native == {key: value["sha256"] for key, value in after["report"]["native_backend"]["files"].items()},
        "Paired native fingerprints differ")
    audit_path = relative_file(root, audit_name+"/audit.json")
    audit = read(audit_path)
    require(audit["summary"]["status"] == "exact", "Strict paired audit did not pass")
    for label, run in (("baseline", before), ("optimized", after)):
        require(audit[label]["report_sha256"] == run["sha256"]
            and audit[label]["execution_start_sha256"] == run["execution_start_sha256"],
            "Strict audit is not bound to these runs")
    require(set(before["report"]["datasets"]) == set(after["report"]["datasets"])
        == set(audit["datasets"]), "Dataset sets differ")
    result = dict(schema="observer-workers-common-summary-v1",
        created_utc=datetime.now(timezone.utc).isoformat(), summarizer_sha256=digest(__file__),
        source_fingerprints_identical=True, source_file_count=len(before_sources),
        native_fingerprints_identical=True, native_sha256=native,
        strict_audit=dict(path=str(audit_path), sha256=digest(audit_path), summary=audit["summary"]),
        settings={before_name: before["report"]["settings"], after_name: after["report"]["settings"]},
        runs={before_name: {}, after_name: {}}, comparisons={},
        semantics=dict(scope="same known-calibration synthetic inputs; white-line module only; no camera estimation, decode, advertising rendering or scoring timed",
            measurements="all original call samples retained including first, cut and outliers; slow runs use input_seq rather than completion order",
            nested="caller roundtrip includes worker and observer IPC; worker pipeline, observer-process, and task-sum measurements overlap and must not be added",
            memory="shared-buffer values exclude interpreter RSS and private native workspaces; output capacity is part of shared total, not extra",
            workers="configured workers are startup resources; actual participating indices and parent/group work are recorded separately",
            recommendation="one sequential run per setting cannot establish causal tail-latency superiority; retain any reversed-order repeat separately"))
    total_frames = 0
    for name in before["report"]["datasets"]:
        left_report, left_frames = dataset_file(before, name)
        right_report, right_frames = dataset_file(after, name)
        hashes = [hashlib.sha256(), hashlib.sha256()]
        routes = {key: {route: Route() for route in ("serial", "burst")}
            for key in (before_name, after_name)}
        expected = 1 if name.endswith("_one_line") else 2 if name.endswith("_two_line") else 3 if name.endswith("_three_line") else None
        require(expected is not None, "Unknown named synthetic view")
        count = 0
        for sequence, pair in enumerate(zip_longest(rows(left_frames, hashes[0]), rows(right_frames, hashes[1]))):
            left, right = pair
            require(left is not None and right is not None, "Paired frame count differs")
            require(left["input_seq"] == right["input_seq"] == sequence, "Non-contiguous source order")
            require(canonical(left["input"]) == canonical(right["input"]), "Paired full inputs differ")
            reference_output = canonical(left["serial_outputs"])
            require(all(canonical(row[route+"_outputs"]) == reference_output
                for row in pair for route in ("serial", "burst")), "Four-route full output records differ")
            reference_work = canonical(workload_counts(left["serial"]["workload"]))
            require(all(canonical(workload_counts(row[route]["workload"])) == reference_work
                for row in pair for route in ("serial", "burst")), "Four-route actual workload differs")
            for key, run, row in ((before_name, before, left), (after_name, after, right)):
                require(row["comparison"]["bitwise_exact"] is True
                    and row["comparison"]["numeric_exact"] is True, "Recorded serial/burst mismatch")
                for route in ("serial", "burst"):
                    routes[key][route].add(row, route, expected, run["report"]["settings"]["observer_workers"])
            count += 1
        for index, (key, report) in enumerate(((before_name, left_report), (after_name, right_report))):
            require(hashes[index].hexdigest() == report["frames_sha256"], "Complete frames SHA differs")
            require(report["summary"]["frames"] == count, "Recorded frame count differs")
            result["runs"][key][name] = dict(frames=count, startup=startup_summary(report["startup"]),
                frames_sha256=hashes[index].hexdigest(),
                routes={route: accumulator.finish(report["summary"][route])
                    for route, accumulator in routes[key].items()})
        strict_dataset = audit["datasets"][name]
        require(strict_dataset["frames"] == count and strict_dataset["canonical_inputs_exact"]
            and strict_dataset["complete_output_records_exact"], "Strict audit scope differs")
        require(not strict_dataset["workload_audit"]["unavailable_counter_values"], "Strict workload audit has unknown values")
        result["comparisons"][name] = dict(frames=count, input_records_exact=True,
            complete_four_route_output_records_exact=True, complete_four_route_workload_counts_exact=True,
            strict_workload_audit=strict_dataset["workload_audit"],
            changes_after_minus_before={route: {metric:
                result["runs"][after_name][name]["routes"][route]["full_synchronous_call_ms"][metric]
                - result["runs"][before_name][name]["routes"][route]["full_synchronous_call_ms"][metric]
                for metric in ("mean", "p95", "p99", "max")}
                for route in ("serial", "burst")})
        total_frames += count
    require(total_frames == audit["summary"]["frames"], "Strict audit total scope differs")
    result["frames"] = total_frames
    output.parent.mkdir(parents=True, exist_ok=True)
    require(not output.exists(), "Refusing to overwrite existing summary")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--before", default="observers2")
    parser.add_argument("--after", default="observers3")
    parser.add_argument("--audit", default="comparison")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    result = summarize(root, args.before, args.after, args.audit,
        args.output.resolve() if args.output is not None else root/"summary.json")
    print(json.dumps(dict(frames=result["frames"], output=str(args.output or root/"summary.json"),
        comparisons=result["comparisons"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
