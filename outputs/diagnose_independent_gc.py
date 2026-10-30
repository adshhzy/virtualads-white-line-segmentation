"""Observe root-process GC intervals without changing any GC behavior.

The official benchmark driver and its original timed_call timer stay unchanged.
This diagnostic adds a callback and constant-count primitive capture arrays;
its observations are separate evidence, not a replacement performance result.
"""
from array import array
import argparse
import gc
from itertools import count
import json
from pathlib import Path
import sys
from threading import get_ident
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def overlap(start, end, interval):
    return max(0., min(end, interval["end"])-max(start, interval["start"]))*1000.


def pair_events(events):
    active, intervals, unpaired = {}, [], []
    for timestamp, phase, generation, thread_id in events:
        key = generation, thread_id
        if phase == "start":
            if key in active:
                unpaired.append(dict(phase="duplicate_start", generation=generation,
                    thread_id=thread_id, counter=active[key]))
            active[key] = timestamp
        elif phase == "stop":
            started = active.pop(key, None)
            if started is None:
                unpaired.append(dict(phase=phase, generation=generation, thread_id=thread_id,
                    counter=timestamp))
            else:
                intervals.append(dict(start=started, end=timestamp,
                    duration_ms=(timestamp-started)*1000., generation=generation, thread_id=thread_id))
    unpaired.extend(dict(phase="unclosed_start", generation=key[0], thread_id=key[1], counter=value)
        for key, value in active.items())
    return intervals, unpaired


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/independent_10ms_gc_diagnostic")
    parser.add_argument("--reference-records", type=Path,
        default=ROOT/"outputs/independent_10ms_release/stress_baseline")
    parser.add_argument("--live-frames", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--slow-ms", type=float, default=10.)
    args = parser.parse_args(argv)
    from scripts import benchmark_independent_latency as benchmark
    from scripts.benchmark_realtime import canonical, statistics
    if args.live_frames <= 0:
        raise ValueError("live-frames must be positive")
    capacity = args.live_frames*2
    names = ("route", "frame_id", "timestamp_ms", "caller_thread_id", "call_started", "call_ended",
        "call_wall_ms", "worker_pipeline_ms", "worker_ready_counter", "return_delay_ms",
        "copy_ms", "output_copy_ms", "lane_lock_wait_ms", "lane_capacity_wait_ms", "worker_pid")
    columns = {name: array("d", [0.])*capacity for name in names}
    slots, events = count(), []
    captured = 0
    original = benchmark.timed_call
    enabled_before = gc.isenabled()
    thresholds_before = gc.get_threshold()

    def callback(phase, info):
        events.append((perf_counter(), phase, info.get("generation", -1), get_ident()))

    def observed_call(target, packet, method, kwargs):
        nonlocal captured
        result, measured = original(target, packet, method, kwargs)
        slot = next(slots)
        if slot >= capacity:
            raise RuntimeError("Unexpected extra timed call in the single-view diagnostic")
        process = result.diagnostics.get("independent_process", {})
        worker = process.get("worker_pipeline_ms", {})
        values = (int(target.__class__.__name__ == "SynchronousOrderedSegmenter"),
            packet.frame_id, packet.timestamp_ms, measured["caller_thread_id"],
            measured["call_started"], measured["call_ended"], measured["call_wall_ms"],
            worker.get("total", 0.), process.get("result_ready_counter", 0.),
            process.get("return_delay_ms", 0.), process.get("copy_ms", 0.),
            process.get("caller_output_copy_ms", 0.), process.get("lane_lock_wait_ms", 0.),
            process.get("lane_capacity_wait_ms", 0.), process.get("pid", 0))
        for name, value in zip(names, values):
            columns[name][slot] = value
        captured += 1
        return result, measured

    core_options = dict(independent_workers=4, raster_backend="native",
        observer_options=dict(backend="native", compute_uncertainty=False))
    benchmark.timed_call = observed_call
    gc.callbacks.append(callback)
    try:
        result = benchmark.main(["--output", str(args.output), "--suites", "synthetic",
            "--views", "one", "--live-frames", str(args.live_frames), "--seed", str(args.seed),
            "--warmup-frames", "18", "--width", "1920", "--height", "1080", "--fps", "30",
            "--backend", "native", "--observer-workers", "2", "--observer-execution", "process",
            "--callers", "4", "--opencv-threads", "1", "--prepare-inputs",
            "--reference-records", str(args.reference_records),
            "--core-options-json", json.dumps(core_options)])
    finally:
        gc.callbacks.remove(callback)
        benchmark.timed_call = original
    intervals, unpaired = pair_events(events)
    calls, slow = [], []
    for index in range(captured):
        row = {name: columns[name][index] for name in names}
        row["route"] = "burst" if row["route"] else "serial"
        for name in ("frame_id", "caller_thread_id", "worker_pid"):
            row[name] = int(row[name])
        row["input_seq"] = row["frame_id"]-18
        received = row["worker_ready_counter"]+row["return_delay_ms"]/1000.
        row["gc_during_call"] = [dict(interval, overlap_ms=overlap(
            row["call_started"], row["call_ended"], interval)) for interval in intervals
            if overlap(row["call_started"], row["call_ended"], interval) > 0.]
        row["gc_during_ready_to_receive"] = [dict(interval, overlap_ms=overlap(
            row["worker_ready_counter"], received, interval)) for interval in intervals
            if row["worker_ready_counter"] > 0. and
                overlap(row["worker_ready_counter"], received, interval) > 0.]
        row["gc_overlap_call_ms"] = sum(event["overlap_ms"] for event in row["gc_during_call"])
        row["gc_overlap_ready_to_receive_ms"] = sum(event["overlap_ms"]
            for event in row["gc_during_ready_to_receive"])
        row["interpretation"] = ("observed_gc_overlap_is_correlation_not_causal_proof"
            if row["gc_during_ready_to_receive"] else
            "no_observed_root_gc_overlap_in_ready_to_receive; do_not_attribute_return_delay_to_gc")
        calls.append(row)
        if row["call_wall_ms"] >= args.slow_ms:
            slow.append(row)
    summary = {}
    for route in ("serial", "burst"):
        subset = [row for row in calls if row["route"] == route]
        tails = [row for row in slow if row["route"] == route]
        summary[route] = dict(calls=len(subset), slow_calls=len(tails),
            wall_ms=statistics([row["call_wall_ms"] for row in subset]),
            return_delay_ms=statistics([row["return_delay_ms"] for row in subset]),
            slow_call_gc_overlap=sum(bool(row["gc_during_call"]) for row in tails),
            slow_ready_to_receive_gc_overlap=sum(bool(row["gc_during_ready_to_receive"]) for row in tails),
            slow_input_sequences=[row["input_seq"] for row in tails])
    observation = dict(schema="independent-root-gc-observation-v1", summary=summary,
        gc_enabled_before=enabled_before, gc_enabled_after=gc.isenabled(),
        gc_thresholds_before=thresholds_before, gc_thresholds_after=gc.get_threshold(),
        gc_intervals=intervals, unpaired_gc_events=unpaired, calls=calls, slow_calls=slow,
        official_driver_run_status=result["status"],
        semantics=dict(gc="only root-process start/stop perf_counter, generation and thread ID observed; no disable/collect/freeze/tuning",
            timing="original benchmark timed_call and its exact start/end retained; observer capture is after each call timer",
            scope="worker-process GC is not observed; caller capture uses primitive arrays to avoid retaining diagnostic trees",
            caution="the callback and capture add small instrumentation cost and can affect scheduling; overlap alone does not prove causation, absent overlap does not support a GC attribution"))
    (args.output/"gc_observation.json").write_text(json.dumps(observation, indent=2,
        allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    print("GC_OBSERVATION "+canonical(summary), flush=True)
    return observation


if __name__ == "__main__":
    main()
