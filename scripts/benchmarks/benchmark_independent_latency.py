"""Measure isolated independent calls and simultaneous synchronous callers.

The same inputs first run directly, one at a time, then enter an independent
adapter in bursts of up to four caller threads. Decoding/generation, physical
width warmup, observer startup, scoring and report I/O are outside call timers.
Stage elapsed time and the originating thread's CPU time are different metrics;
subtracting an explicit resource wait from elapsed time does not measure CPU.
"""
from __future__ import annotations

import argparse
from array import array
from copy import deepcopy
from datetime import datetime, timezone
import importlib
import inspect
from itertools import islice
import json
from numbers import Integral
from pathlib import Path
import sys
from threading import Barrier, Lock, Thread, get_ident
from time import perf_counter, thread_time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.benchmark_realtime import (canonical, compare_results, execution_sources,
    file_hash, input_record, jsonable, native_backend_record, observation_workload,
    output_record, statistics as basic_statistics, verify_native_backend)
from scripts.benchmarks.benchmark_synchronous_ordering import (core_call_arguments,
    packet_from_sample, save_review, synthetic_packets)


def statistics(values):
    """Extend this benchmark only; historical runners keep their old schema."""
    values = np.asarray(values, np.float64)
    result = basic_statistics(values)
    result["p99"] = float(np.percentile(values, 99)) if values.size else None
    return result


def slow_frame_statistics(sequences, values):
    """Runs of >=10ms frames in contiguous source input_seq order, not arrival."""
    sequences, values = np.asarray(sequences, np.int64), np.asarray(values, np.float64)
    if len(sequences) != len(values):
        raise ValueError("Source sequences and latency measurements differ in length")
    order = np.argsort(sequences, kind="stable")
    ordered = sequences[order]
    if len(ordered) > 1 and np.any(np.diff(ordered) != 1):
        raise ValueError("Summary source input_seq values must be unique and contiguous")
    slow = values[order] >= 10.
    changes = np.diff(np.r_[False, slow, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    lengths = ends-starts
    sizes, counts = np.unique(lengths, return_counts=True)
    longest = int(np.argmax(lengths)) if lengths.size else None
    return dict(threshold_ms=10., comparison=">=", order="source_input_seq",
        frames=len(values), slow_frames=int(np.count_nonzero(slow)),
        slow_ratio=float(np.count_nonzero(slow)/len(values)) if len(values) else None,
        run_count=len(lengths), longest_run_frames=int(lengths.max()) if lengths.size else 0,
        run_length_distribution={str(int(size)): int(count) for size, count in zip(sizes, counts)},
        longest_run_start_input_seq=None if longest is None else int(ordered[starts[longest]]),
        longest_run_end_input_seq=None if longest is None else int(ordered[ends[longest]-1]))


def input_batches(packets, size=4):
    if not 1 <= size <= 4:
        raise ValueError("A burst must contain between one and four callers")
    iterator = iter(packets)
    while batch := list(islice(iterator, size)):
        yield batch


def independent_arguments(packet):
    method, kwargs = core_call_arguments(packet, False)
    # The motion input is retained and validated, but independent mode ignores
    # it. Its source arrays and SHA therefore match the existing release data.
    return method, dict(kwargs, processing_mode="independent")


def timed_call(target, packet, method, kwargs):
    """Only the synchronous call is inside these wall and caller-CPU timers."""
    caller_id = get_ident()
    cpu_start = thread_time()
    started = perf_counter()
    result = getattr(target, method)(packet.image, packet.frame_id,
        packet.timestamp_ms, **kwargs)
    ended = perf_counter()
    cpu_ended = thread_time()
    return result, dict(call_wall_ms=(ended-started)*1000.,
        caller_thread_cpu_ms=(cpu_ended-cpu_start)*1000.,
        caller_thread_id=caller_id, call_started=started, call_ended=ended)


def run_burst_batch(adapter, batch, *, timeout_s=30.):
    """A barrier models an external burst; every caller returns its own frame.

    Thread construction and the barrier are outside individual call timers.
    There is no gate between a released caller and its timed synchronous call,
    and no intentional sleep or source-order waiting in this benchmark.
    """
    ready = Barrier(len(batch)+1, timeout=timeout_s)
    results, measured = [None]*len(batch), [None]*len(batch)
    errors, lock = [], Lock()

    def caller(index):
        try:
            ready.wait()
            packet, method, kwargs = batch[index]
            # Processing mode belongs to the adapter; its public calls inherit
            # that mode rather than asking it to bypass its current contract.
            options = {key: value for key, value in kwargs.items()
                       if key != "processing_mode"}
            results[index], measured[index] = timed_call(adapter, packet, method, options)
        except BaseException as error:
            with lock:
                errors.append(error)

    threads = [Thread(target=caller, args=(index,), name=f"independent-caller-{index}")
               for index in range(len(batch))]
    for worker in threads:
        worker.start()
    try:
        ready.wait()
        deadline = perf_counter()+timeout_s
        for worker in threads:
            worker.join(timeout=max(0., deadline-perf_counter()))
        if any(worker.is_alive() for worker in threads):
            raise TimeoutError("An independent synchronous caller did not finish")
        if errors:
            raise errors[0]
        return results, measured
    finally:
        ready.abort()
        for worker in threads:
            worker.join(timeout=timeout_s)


def elapsed_breakdown(timings, independent_process=None):
    """A wall-time partition, using only explicitly measured stage intervals.

    Observer subtimers (LSD/sampling/SVD) overlap this observation interval and
    are deliberately not included in this additive core partition.
    """
    raw = {key: float(value) for key, value in timings.items()}
    total = raw.get("total")
    if independent_process is not None:
        # The outer call runs transport in the caller. Its roundtrip contains
        # worker execution, so worker stages must not also enter this partition.
        fields = dict(frame_lane_wait="lane_wait_ms", frame_validation="validation_ms",
            frame_copy="copy_ms", frame_send="send_ms",
            frame_roundtrip="wait_worker_and_return_ms",
            frame_output_copy="caller_output_copy_ms",
            frame_startup="startup_this_call_ms")
        stages = {label: (None if independent_process.get(source) is None else
            float(independent_process[source])) for label, source in fields.items()}
        stages["other_elapsed"] = (None if total is None else
            total-sum(value for value in stages.values() if value is not None))
        worker = independent_process.get("worker_pipeline_ms")
        return dict(core_total_ms=total,
            timing_scope="caller_transport_with_worker_pipeline_nested",
            stages_elapsed_ms=stages,
            stages_thread_cpu_ms={key: None for key in stages}, raw_core_timings_ms=raw,
            worker_pipeline=None if worker is None else elapsed_breakdown(worker))
    observed, wait = raw.get("block_observation"), raw.get("observer_resource_wait")
    observation_after_wait = None
    if observed is not None and wait is not None:
        if wait < 0. or wait > observed+1e-6:
            raise ValueError("Observer resource wait is not a subset of observation elapsed time")
        observation_after_wait = observed-wait
    stages = dict(input_validation=raw.get("input_validation"),
        projection=raw.get("projection"), shared_preparation=raw.get("shared_preparation"),
        observation_resource_wait=wait,
        observation_after_resource_wait_elapsed=observation_after_wait,
        position_correction=raw.get("position_tracking"),
        protection_raster=raw.get("protection_raster"),
        motion=raw.get("protection_motion"))
    # If the core lacks an explicit wait, retain the whole observation interval
    # as a single measured stage instead of silently treating the wait as zero.
    if observation_after_wait is None:
        stages["observation_unpartitioned_elapsed"] = observed
    stages["other_elapsed"] = (None if total is None else
        total-sum(value for value in stages.values() if value is not None))
    return dict(core_total_ms=total, timing_scope="in_process_core",
        stages_elapsed_ms=stages,
        stages_thread_cpu_ms={key: None for key in stages}, raw_core_timings_ms=raw,
        worker_pipeline=None)


def measured_record(result, measured):
    workload = observation_workload(result)
    independent = deepcopy(result.diagnostics.get("independent_process"))
    if independent is not None and "worker_pipeline_ms" not in independent:
        # Compatibility with factories that expose the explicitly owned worker
        # timings at the outer diagnostics level instead of inside transport.
        worker = result.diagnostics.get("worker_pipeline_ms")
        if worker is not None:
            independent["worker_pipeline_ms"] = deepcopy(worker)
    return dict(**measured, **elapsed_breakdown(result.timings_ms, independent),
        observer_task_elapsed_ms=workload["stages_ms"], workload=workload,
        independent_process=jsonable(independent),
        ordering=jsonable(result.diagnostics.get("ordering")))


class SummaryAccumulator:
    """Keep numeric series, never full frame records or diagnostic objects.

    Each metric owns one native double array. The number of Python containers
    therefore depends on the metric schema, rather than the number of frames.
    """
    scalar_keys = ("call_wall_ms", "caller_thread_cpu_ms", "core_total_ms")

    def __init__(self):
        self.counters = dict(frames=0, processed=0, failed_frames=0, dropped_frames=0,
            serial_burst_numeric_exact_frames=0, serial_burst_bitwise_exact_frames=0,
            historical_compared_frames=0, historical_exact_frames=0)
        self.source_sequences = array("q")
        self.explicit_sequences = 0
        self.routes = {route: dict(scalars={key: array("d") for key in self.scalar_keys},
            stages_elapsed_ms={}, observer_task_elapsed_ms={}, independent_process_ms={},
            worker_stages={}, worker_total=array("d"), worker_frames=0, below_10=0)
            for route in ("serial", "burst")}

    @staticmethod
    def append_mapping(target, values):
        for key, value in values.items():
            if key not in target:
                target[key] = array("d")
            if value is not None:
                target[key].append(float(value))

    def add(self, row):
        sequence = row.get("input_seq", self.counters["frames"])
        if isinstance(sequence, bool) or not isinstance(sequence, Integral) or sequence < 0:
            raise ValueError("Summary input_seq must be a nonnegative integer")
        self.source_sequences.append(int(sequence))
        self.explicit_sequences += int("input_seq" in row)
        self.counters["frames"] += 1
        self.counters["processed"] += 1
        self.counters["serial_burst_numeric_exact_frames"] += int(row["comparison"]["numeric_exact"])
        self.counters["serial_burst_bitwise_exact_frames"] += int(row["comparison"]["bitwise_exact"])
        self.counters["historical_compared_frames"] += int(row["historical_comparison"] is not None)
        self.counters["historical_exact_frames"] += int(row["historical_comparison"] is True)
        for route, saved in self.routes.items():
            measured = row[route]
            for key in self.scalar_keys:
                if measured[key] is not None:
                    saved["scalars"][key].append(float(measured[key]))
            for category in ("stages_elapsed_ms", "observer_task_elapsed_ms"):
                self.append_mapping(saved[category], measured[category])
            saved["below_10"] += int(measured["call_wall_ms"] < 10.)
            process = measured.get("independent_process")
            if process is not None:
                for key, value in process.items():
                    if (key.endswith("_ms") and isinstance(value, (float, int))
                            and not isinstance(value, bool)):
                        if key not in saved["independent_process_ms"]:
                            saved["independent_process_ms"][key] = array("d")
                        saved["independent_process_ms"][key].append(float(value))
            worker = measured.get("worker_pipeline")
            if worker is not None:
                saved["worker_frames"] += 1
                if worker["core_total_ms"] is not None:
                    saved["worker_total"].append(float(worker["core_total_ms"]))
                self.append_mapping(saved["worker_stages"], worker["stages_elapsed_ms"])

    def finish(self):
        if self.explicit_sequences not in (0, self.counters["frames"]):
            raise ValueError("Summary cannot mix explicit source sequences with implicit row order")
        output = dict(self.counters)
        for route, saved in self.routes.items():
            output[route] = {key: statistics(saved["scalars"][key]) for key in self.scalar_keys}
            for category in ("stages_elapsed_ms", "observer_task_elapsed_ms", "independent_process_ms"):
                output[route][category] = {key: statistics(values)
                    for key, values in sorted(saved[category].items())}
            output[route]["call_wall_below_10ms_frames"] = saved["below_10"]
            slow = slow_frame_statistics(self.source_sequences, saved["scalars"]["call_wall_ms"])
            output[route]["call_wall_at_or_above_10ms_frames"] = slow["slow_frames"]
            output[route]["call_wall_at_or_above_10ms_ratio"] = slow["slow_ratio"]
            output[route]["slow_frames_10ms"] = slow
            output[route]["stages_thread_cpu_ms"] = None
            output[route]["worker_pipeline"] = dict(frames=saved["worker_frames"],
                core_total_ms=statistics(saved["worker_total"]),
                stages_elapsed_ms={key: statistics(values)
                    for key, values in sorted(saved["worker_stages"].items())},
                stages_thread_cpu_ms=None)
        return output


def summarize(rows):
    accumulator = SummaryAccumulator()
    for row in rows:
        accumulator.add(row)
    return accumulator.finish()


class ReferenceRecords:
    """Read immutable recorded outputs, matched by dataset, ordinal and input SHA."""
    def __init__(self, root):
        self.root = None if root is None else Path(root).resolve()
        self._current = None
        self._inputs, self._outputs = {}, {}
        self.files = {}

    def prepare_dataset(self, dataset):
        """Cache only canonical strings, before live timers or resource startup."""
        if self.root is None:
            return
        if self._current != dataset:
            path = self.root/dataset/"frames.jsonl"
            self._inputs, self._outputs = {}, {}
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = int(row["input_seq"])
                    if key in self._inputs:
                        raise ValueError("Duplicate historical input sequence")
                    expected = row.get("synchronous_outputs", row.get("burst_outputs"))
                    if expected is None:
                        raise ValueError("Historical reference has no independent outputs")
                    self._inputs[key] = canonical(row["input"])
                    self._outputs[key] = canonical(expected)
            self._current = dataset
            self.files[str(path)] = file_hash(path)

    def match(self, dataset, sequence, sample_input, actual_outputs):
        if self.root is None:
            return None
        self.prepare_dataset(dataset)
        if sequence not in self._inputs:
            raise ValueError(f"Historical reference lacks {dataset} input {sequence}")
        if self._inputs[sequence] != canonical(sample_input):
            raise ValueError(f"Historical input differs: {dataset} input {sequence}")
        return self._outputs[sequence] == canonical(actual_outputs)

    def verify(self):
        for path, expected in self.files.items():
            if file_hash(path) != expected:
                raise ValueError("Historical reference changed during the benchmark")


def resolve_factory(specification):
    module, separator, name = specification.partition(":")
    if not separator or not module or not name:
        raise ValueError("Core factory must be module:callable")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise ValueError("Core factory is not callable")
    return factory


def factory_record(factory):
    path = inspect.getsourcefile(factory)
    return dict(module=getattr(factory, "__module__", None),
        name=getattr(factory, "__qualname__", repr(factory)),
        source_path=path, source_sha256=file_hash(path) if path and Path(path).is_file() else None)


def core_options(args, profile):
    options = dict(estimate_motion=False, observer_mode="lsd", tracking_mode="ema",
        processing_mode="independent", observer_workers=args.observer_workers,
        observer_execution=args.observer_execution, observer_options={"backend": args.backend})
    options.update(deepcopy(getattr(args, "core_options", {})))
    if options.get("processing_mode") != "independent":
        raise ValueError("This benchmark requires independent core processing")
    if options.get("estimate_motion") is not False:
        raise ValueError("Camera/motion estimation is outside this benchmark")
    if profile is not None:
        if "width_profile" in options:
            raise ValueError("The generated frozen width profile cannot be replaced")
        options["width_profile"] = deepcopy(profile)
    return options


def start_core_observers(core, packet, *, prepare_inputs=False):
    """Prestart resources, optionally using input metadata without passing pixels.

    Default startup remains compatible with the immutable baseline API. An
    explicit preparation request must be supported by the selected factory;
    calling its old zero-argument startup would conceal an unprepared run.
    """
    if not prepare_inputs:
        return core.start_observers()
    options = dict(processing_mode="independent", frame_shape=tuple(packet.image.shape),
        occlusion_dtype=None if packet.occlusion_mask is None else packet.occlusion_mask.dtype.name)
    try:
        inspect.signature(core.start_observers).bind(**options)
    except (TypeError, ValueError) as error:
        raise ValueError("--prepare-inputs requires a core with "
            "start_observers(processing_mode=..., frame_shape=..., occlusion_dtype=...); "
            "the selected core factory does not support this preparation API") from error
    return core.start_observers(**options)


def review_selected(dataset, sequence, live_frames):
    if dataset == "seven_static":
        return True
    index = sequence % live_frames if dataset == "seven_derived" else sequence
    return index in (0, live_frames//2, live_frames-1)


def run_dataset(name, packets, profile_holder, output, args, *, core_factory,
                references, adapter_factory=None):
    if adapter_factory is None:
        from white_line.synchronous_ordering import SynchronousOrderedSegmenter
        adapter_factory = SynchronousOrderedSegmenter
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    iterator = iter(packets)
    first = next(iterator)
    profile = deepcopy(profile_holder.get("profile"))
    options = core_options(args, profile)
    references.prepare_dataset(name)
    serial_core = core_factory(**deepcopy(options))
    burst_core = core_factory(**deepcopy(options))
    adapter = adapter_factory(burst_core, processing_mode="independent", close_core=True)
    summary, batches, startup = SummaryAccumulator(), [], {}
    sequence = 0
    try:
        for label, core in (("serial", serial_core), ("burst", burst_core)):
            start = perf_counter()
            prepare_inputs = bool(getattr(args, "prepare_inputs", False))
            info = start_core_observers(core, first, prepare_inputs=prepare_inputs)
            startup[label] = dict(wall_ms=(perf_counter()-start)*1000., info=info,
                input_preparation_request=dict(enabled=prepare_inputs,
                    frame_shape=list(first.image.shape) if prepare_inputs else None,
                    occlusion_dtype=(first.occlusion_mask.dtype.name
                        if prepare_inputs and first.occlusion_mask is not None else None)))

        def source():
            nonlocal first
            initial, first = first, None
            yield initial
            initial = None
            yield from iterator

        with (output/"frames.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for packets_batch in input_batches(source(), args.callers):
                batch, inputs, serial_results, serial_measured = [], [], [], []
                first_sequence = sequence
                for packet in packets_batch:
                    method, kwargs = independent_arguments(packet)
                    inputs.append(input_record(packet))
                    result, measured = timed_call(serial_core, packet, method, kwargs)
                    serial_results.append(result)
                    serial_measured.append(measured)
                    batch.append((packet, method, kwargs))
                burst_results, burst_measured = run_burst_batch(adapter, batch,
                    timeout_s=args.wait_timeout_s)
                starts = [value["call_started"] for value in burst_measured]
                finishes = [value["call_ended"] for value in burst_measured]
                batches.append(dict(first_input_seq=first_sequence, frames=len(batch),
                    caller_start_order=sorted(range(first_sequence, first_sequence+len(batch)),
                        key=lambda seq: starts[seq-first_sequence]),
                    call_span_ms=(max(finishes)-min(starts))*1000.))
                for index, ((packet, _, _), before, after) in enumerate(zip(batch,
                        serial_results, burst_results)):
                    if input_record(packet) != inputs[index]:
                        raise ValueError("A segmenter modified its source input")
                    for result in (before, after):
                        if (result.frame_id != packet.frame_id or
                                result.timestamp_ms != packet.timestamp_ms or
                                result.scene_id != packet.scene_id):
                            raise ValueError("A caller received another frame's result")
                    identity = after.diagnostics["ordering"]
                    if identity["execution_thread_id"] != burst_measured[index]["caller_thread_id"]:
                        raise ValueError("Synchronous API execution left its originating caller")
                    observed = sum(parent.get("observation") is not None
                        for parent in after.diagnostics.get("parents", {}).values())
                    expected = packet.metadata.get("expected_observed_parents")
                    if expected is not None and observed != expected:
                        raise ValueError(f"Expected {expected} visible parent lines, got {observed}")
                    serial_outputs, burst_outputs = output_record(before), output_record(after)
                    historical = references.match(name, sequence, inputs[index], burst_outputs)
                    serial_measurement = measured_record(before, serial_measured[index])
                    burst_measurement = measured_record(after, burst_measured[index])
                    for measurement in (serial_measurement, burst_measurement):
                        measurement.pop("call_started")
                        measurement.pop("call_ended")
                    row = dict(input_seq=sequence, scene_id=packet.scene_id,
                        frame_id=packet.frame_id, timestamp_ms=packet.timestamp_ms,
                        input=inputs[index], source_metadata=jsonable(packet.metadata),
                        observed_parents=observed, serial=serial_measurement,
                        burst=burst_measurement, comparison=compare_results(before, after),
                        historical_comparison=historical,
                        serial_outputs=serial_outputs, burst_outputs=burst_outputs)
                    if (getattr(args, "review", False) and
                            review_selected(name, sequence, args.live_frames)):
                        relative = f"review/{sequence:06d}.jpg"
                        save_review(packet, after, output/relative)
                        row["review_image"] = relative
                    stream.write(canonical(row)+"\n")
                    summary.add(row)
                    row = None
                    sequence += 1
                stream.flush()
                # Only numeric series survive between batches. Clear loop-local
                # aliases too: kwargs/_ can own the last full-frame input mask,
                # and measured records can own deep worker diagnostic trees.
                batch.clear()
                packets_batch.clear()
                inputs.clear()
                serial_results.clear()
                burst_results.clear()
                serial_measured.clear()
                burst_measured.clear()
                packet = result = before = after = first = kwargs = _ = row = None
                serial_measurement = burst_measurement = measurement = identity = None
                serial_outputs = burst_outputs = None
        snapshot = adapter.snapshot()
        if snapshot["counters"]["processed"] != summary.counters["frames"]:
            raise ValueError("The adapter did not process every submitted frame exactly once")
        report = dict(schema="independent-latency-dataset-v1", dataset=name,
            core_options=jsonable(options), profile=profile, startup=startup,
            summary=summary.finish(), bursts=batches, ingress_snapshot=snapshot,
            retained_full_frame_records=0,
            max_cached_input_packets=args.callers, frames_file="frames.jsonl",
            frames_sha256=file_hash(output/"frames.jsonl"))
        (output/"report.json").write_text(json.dumps(jsonable(report), indent=2,
            allow_nan=False)+"\n", encoding="utf-8", newline="\n")
        return report
    finally:
        try:
            adapter.close()
        finally:
            serial_core.close()


def run_benchmark(args, *, core_factory=None):
    if core_factory is None:
        core_factory = resolve_factory(args.core_factory)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite latency evidence")
    if (args.live_frames < 1 or args.warmup_frames < 0 or args.opencv_threads < 1 or
            not 1 <= args.callers <= 4 or args.wait_timeout_s <= 0.):
        raise ValueError("Invalid frame, caller or timeout configuration")
    if len(set(args.suites)) != len(args.suites) or len(set(args.views)) != len(args.views):
        raise ValueError("Choose each suite and view at most once")
    cv2.setNumThreads(args.opencv_threads)  # Explicit benchmark process setting.
    from experiments.evaluation.evaluate_refined import runtime_metadata
    from experiments.scenes.full_line_scenes import iter_seven_full_line_frames
    native = native_backend_record(args.backend)
    sources, factory = execution_sources(), factory_record(core_factory)
    references = ReferenceRecords(args.reference_records)
    args.output.mkdir(parents=True)
    report = dict(schema="independent-latency-benchmark-v1",
        created_utc=datetime.now(timezone.utc).isoformat(), settings=jsonable(vars(args)),
        runtime=runtime_metadata(), core_factory=factory, native_backend=native,
        source_sha256_at_start=sources, datasets={},
        timing_semantics=dict(serial="direct independent core call, one frame at a time",
            burst="up to four simultaneous caller threads, synchronous independent adapter",
            all_frames="every supplied frame returns to its originating caller; no skipping",
            source="input calibration/motion supplied; no camera estimation, GPU or ad rendering",
            excluded="generation/decoding, frozen physical-width warmup, observer startup, scoring and I/O",
            startup_preparation="--prepare-inputs passes only first-frame shape/mask dtype to explicit startup for allocation, page touch and attachment; returned startup info preserves actual allocated bytes/no-images metadata; no user pixels, LSD, projection, raster or submitted frame are hidden in this option",
            first_frame="first live calls are included; no timed-frame priming or discarded outliers",
            tail_metrics="P99 uses NumPy percentile with the same interpolation as P95; >=10ms ratio and consecutive slow-frame runs use dataset source input_seq order, not thread completion order",
            elapsed_partition="in-process core stages, or caller lane_wait/validation/copy/send/roundtrip/other when a frame-process pool is used; roundtrip contains worker execution and is never added to worker timers",
            observation_after_wait="elapsed observation minus explicit resource wait; includes scheduling, locks, IPC and worker execution, not pure CPU",
            observer_subtimers="LSD/sampling/SVD are summed parent-task wall intervals, nested in observation; they overlap under parallelism and cannot be added to the core partition",
            worker_pipeline="independent_process metadata and worker_pipeline_ms are recorded separately; worker_core/envelope/return_delay are nested diagnostics and are not added to caller roundtrip",
            caller_identity="ordering.execution_thread_id identifies the synchronous API caller; independent_process PID metadata identifies a separate algorithm worker when present",
            cpu="caller_thread_cpu_ms is a diagnostic-only originating-thread counter, excluding worker threads/processes; Windows single-frame readings may be quantized to 0 or 15.625ms and can exceed wall time. Stage CPU is unavailable. Do not infer GIL wait or pure CPU from these counters or wall minus wait; compare independent process lanes as a separate execution architecture",
            synthetic="one/two-line views are calibrated in-frame zoom/crops; three-line view is the unchanged synthetic source with identity transform. Parent counts are checked per frame; use projection_jitter for a continuous three-parent workload. Not real broadcast validation",
            historical="recorded input and full output metadata/hash equality; not a remeasurement of old wall times"))
    (args.output/"execution_start.json").write_text(json.dumps(jsonable(report), indent=2)+"\n",
        encoding="utf-8")
    jobs = []
    if "seven" in args.suites:
        jobs.append(("seven_static", (packet_from_sample(sample)
            for sample in iter_seven_full_line_frames(warmup_frames=0, live_frames=1,
                derived=False)), {}))
        if args.derived:
            jobs.append(("seven_derived", (packet_from_sample(sample)
                for sample in iter_seven_full_line_frames(warmup_frames=0,
                    live_frames=args.live_frames, fps=args.fps, seed=args.seed)), {}))
    if "synthetic" in args.suites:
        for view in args.views:
            holder = {}
            jobs.append((f"synthetic_{args.width}x{args.height}_{view}_line",
                synthetic_packets(view, holder, args), holder))
    summaries = []
    for name, packets, holder in jobs:
        dataset = run_dataset(name, packets, holder, args.output/name, args,
            core_factory=core_factory, references=references)
        report["datasets"][name] = dict(report_path=f"{name}/report.json",
            report_sha256=file_hash(args.output/name/"report.json"), summary=dataset["summary"])
        summaries.append(dataset["summary"])
        print(canonical(dict(dataset=name, summary=dataset["summary"])), flush=True)
        if execution_sources() != sources or factory_record(core_factory) != factory:
            raise ValueError("Execution source changed during latency benchmark")
        verify_native_backend(native)
        references.verify()
    report["source_sha256_at_end"] = execution_sources()
    report["reference_files_sha256"] = references.files
    report["summary"] = {key: sum(value[key] for value in summaries)
        for key in ("frames", "processed", "failed_frames", "dropped_frames",
            "serial_burst_numeric_exact_frames", "serial_burst_bitwise_exact_frames",
            "historical_compared_frames", "historical_exact_frames")}
    totals = report["summary"]
    report["status"] = ("exact" if totals["frames"] == totals["serial_burst_bitwise_exact_frames"]
        and totals["historical_compared_frames"] == totals["historical_exact_frames"] else "differences")
    (args.output/"report.json").write_text(json.dumps(jsonable(report), indent=2,
        allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-records", type=Path)
    parser.add_argument("--suites", nargs="+", choices=("seven", "synthetic"), default=["seven", "synthetic"])
    parser.add_argument("--derived", action="store_true", help="Also evaluate transformed seven-photo sequences")
    parser.add_argument("--views", nargs="+", choices=("one", "two", "three"), default=["one", "two"],
        help="one/two use zoomed crops; three uses the original full view (use projection_jitter to keep all three parents visible)")
    parser.add_argument("--case", choices=("parent_rescue", "projection_jitter", "zoom_cut_occlusion"), default="zoom_cut_occlusion")
    parser.add_argument("--live-frames", type=int, default=24)
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--backend", choices=("auto", "python", "native"), default="native")
    parser.add_argument("--observer-workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--observer-execution", choices=("thread", "process"), default="process")
    parser.add_argument("--opencv-threads", type=int, default=1)
    parser.add_argument("--callers", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--wait-timeout-s", type=float, default=30.)
    parser.add_argument("--prepare-inputs", action="store_true", help="Prepare shared input resources during startup using only shape/mask dtype metadata (requires the new core API)")
    parser.add_argument("--review", action="store_true", help="Save sparse original/reference-ad/alpha composites after all timers in each batch finish")
    parser.add_argument("--core-factory", default="white_line.full_line:FullLineSegmenter")
    parser.add_argument("--core-options-json", default="{}", help="Additional JSON constructor options for the selected core factory")
    args = parser.parse_args(argv)
    args.core_options = json.loads(args.core_options_json)
    if not isinstance(args.core_options, dict):
        raise ValueError("Core options must be a JSON object")
    return run_benchmark(args)


if __name__ == "__main__":
    result = main()
    raise SystemExit(0 if result["status"] == "exact" else 1)
