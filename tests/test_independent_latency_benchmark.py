"""Small deterministic fixtures for timing attribution and complete caller ownership."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from scripts.benchmarks.benchmark_independent_latency import (ReferenceRecords, SummaryAccumulator, core_options,
    elapsed_breakdown, independent_arguments, input_batches, resolve_factory,
    measured_record, review_selected, run_dataset, slow_frame_statistics, start_core_observers,
    statistics as latency_statistics, summarize)
from scripts.benchmarks.benchmark_realtime import ARRAYS, GEOMETRIES, IDS, canonical, statistics
from scripts.benchmarks.benchmark_synchronous_ordering import Packet


def packets(count=5):
    for index in range(count):
        yield Packet(image=np.full((2, 3, 3), index, np.uint8),
            scene_id=f"tiny-{index}", frame_id=(7, 2, 7, 1, 9)[index],
            timestamp_ms=float((90, 0, 90, 0, 30)[index]), phase="live",
            world_to_image=None, parent_segments_world=None, segments_world=None,
            motion_h=np.eye(3), force_cut=False, occlusion_mask=None,
            priors={}, parent_priors={}, metadata={})


class FixtureCore:
    def __init__(self, **options):
        self.options = deepcopy(options)
        self.calls, self.started, self.closed = [], False, False
        self.lock = Lock()

    def start_observers(self):
        self.started = True
        return dict(fixture=True)

    def process_projected(self, image, frame_id, timestamp_ms, **kwargs):
        if not self.started or self.closed:
            raise AssertionError("Observer startup/close is outside live calls")
        if kwargs["processing_mode"] != "independent":
            raise AssertionError("Fixture requires explicit independent processing")
        with self.lock:
            self.calls.append((kwargs["scene_id"], frame_id, timestamp_ms, get_ident()))
        regions = []
        for name in IDS:
            fields = {key: None for key in (*ARRAYS, *GEOMETRIES)}
            fields["projected_endpoints"] = np.full((2, 2), float(image[0, 0, 0]))
            regions.append(SimpleNamespace(region_id=name, bbox=None,
                status="out_of_frame", **fields))
        return SimpleNamespace(frame_id=frame_id, timestamp_ms=timestamp_ms,
            scene_id=kwargs["scene_id"], regions=regions,
            timings_ms=dict(total=12., input_validation=1., projection=2.,
                shared_preparation=.5, block_observation=5., observer_resource_wait=1.,
                position_tracking=.5, protection_raster=1., protection_motion=0.),
            diagnostics={"parents": {"center_midline": {
                "observation": {"timings_ms": {"svd": .75}, "tiles": []}}}})

    process = process_projected

    def close(self):
        self.closed = True


class PreparedFixtureCore(FixtureCore):
    """Return fixture allocation metadata; no shared-memory allocation is needed."""
    def start_observers(self, *, processing_mode=None, frame_shape=None, occlusion_dtype=None):
        self.started = True
        self.preparation = dict(processing_mode=processing_mode,
            frame_shape=frame_shape, occlusion_dtype=occlusion_dtype)
        mask_bytes = (0 if occlusion_dtype is None else
            int(np.prod(frame_shape[:2]))*np.dtype(occlusion_dtype).itemsize)
        return dict(fixture=True, no_images=True, submitted_frames=0,
            allocated_bytes=int(np.prod(frame_shape))+mask_bytes)


def legacy_summary(rows):
    """The previous batch-of-records definition, retained as an equivalence oracle."""
    output = dict(frames=len(rows), processed=len(rows), failed_frames=0, dropped_frames=0,
        serial_burst_numeric_exact_frames=sum(row["comparison"]["numeric_exact"] for row in rows),
        serial_burst_bitwise_exact_frames=sum(row["comparison"]["bitwise_exact"] for row in rows),
        historical_compared_frames=sum(row["historical_comparison"] is not None for row in rows),
        historical_exact_frames=sum(row["historical_comparison"] is True for row in rows))
    for route in ("serial", "burst"):
        subset = [row[route] for row in rows]
        output[route] = {key: statistics([row[key] for row in subset if row[key] is not None])
            for key in ("call_wall_ms", "caller_thread_cpu_ms", "core_total_ms")}
        for category in ("stages_elapsed_ms", "observer_task_elapsed_ms"):
            keys = sorted({key for row in subset for key in row[category]})
            output[route][category] = {key: statistics([row[category][key] for row in subset
                if row[category].get(key) is not None]) for key in keys}
        output[route]["call_wall_below_10ms_frames"] = sum(row["call_wall_ms"] < 10. for row in subset)
        output[route]["stages_thread_cpu_ms"] = None
        processes = [row["independent_process"] for row in subset
            if row.get("independent_process") is not None]
        fields = sorted({key for process in processes for key, value in process.items()
            if key.endswith("_ms") and isinstance(value, (float, int)) and not isinstance(value, bool)})
        output[route]["independent_process_ms"] = {key: statistics([
            process[key] for process in processes if process.get(key) is not None]) for key in fields}
        workers = [row["worker_pipeline"] for row in subset if row.get("worker_pipeline") is not None]
        output[route]["worker_pipeline"] = dict(frames=len(workers),
            core_total_ms=statistics([worker["core_total_ms"] for worker in workers
                if worker["core_total_ms"] is not None]),
            stages_elapsed_ms={key: statistics([worker["stages_elapsed_ms"][key] for worker in workers
                if worker["stages_elapsed_ms"].get(key) is not None])
                for key in sorted({key for worker in workers for key in worker["stages_elapsed_ms"]})},
            stages_thread_cpu_ms=None)
    return output


def without_tail_metrics(value):
    """Compare the unchanged legacy fields while new tail fields are tested directly."""
    added = {"p99", "call_wall_at_or_above_10ms_frames",
             "call_wall_at_or_above_10ms_ratio", "slow_frames_10ms"}
    if isinstance(value, dict):
        return {key: without_tail_metrics(item) for key, item in value.items() if key not in added}
    return value


class IndependentLatencyBenchmarkTests(unittest.TestCase):
    def test_bounded_bursts_include_every_packet_and_keep_motion_as_input(self):
        self.assertEqual([list(batch) for batch in input_batches(range(10))],
                         [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]])
        for size in (0, 5):
            with self.assertRaises(ValueError):
                list(input_batches(range(3), size))
        packet = next(packets(1))
        method, options = independent_arguments(packet)
        self.assertEqual(method, "process_projected")
        self.assertEqual(options["processing_mode"], "independent")
        self.assertIs(options["motion_h"], packet.motion_h)

    def test_elapsed_wait_partition_does_not_claim_to_measure_cpu(self):
        result = elapsed_breakdown(dict(total=12., input_validation=1., projection=2.,
            shared_preparation=.5, block_observation=5., observer_resource_wait=1.,
            position_tracking=.5, protection_raster=1., protection_motion=0.))
        stages = result["stages_elapsed_ms"]
        self.assertEqual(stages["observation_resource_wait"], 1.)
        self.assertEqual(stages["observation_after_resource_wait_elapsed"], 4.)
        self.assertEqual(stages["other_elapsed"], 2.)
        self.assertEqual(sum(stages.values()), 12.)
        self.assertTrue(all(value is None for value in result["stages_thread_cpu_ms"].values()))
        with self.assertRaises(ValueError):
            elapsed_breakdown(dict(block_observation=1., observer_resource_wait=2.))
        unknown = elapsed_breakdown(dict(total=10., block_observation=5.))
        self.assertIsNone(unknown["stages_elapsed_ms"]["observation_resource_wait"])
        self.assertIsNone(unknown["stages_elapsed_ms"]["projection"])
        self.assertEqual(unknown["stages_elapsed_ms"]["observation_unpartitioned_elapsed"], 5.)
        self.assertEqual(unknown["stages_elapsed_ms"]["other_elapsed"], 5.)

    def test_input_preparation_passes_only_metadata_and_rejects_the_old_startup_api(self):
        packet = next(packets(1))
        core = PreparedFixtureCore()
        info = start_core_observers(core, packet, prepare_inputs=True)
        self.assertEqual(core.preparation, dict(processing_mode="independent",
            frame_shape=(2, 3, 3), occlusion_dtype=None))
        self.assertEqual(info["allocated_bytes"], 18)
        self.assertTrue(info["no_images"])
        self.assertEqual(core.calls, [])
        packet.occlusion_mask = np.zeros((2, 3), np.float32)
        info = start_core_observers(core, packet, prepare_inputs=True)
        self.assertEqual(core.preparation["occlusion_dtype"], "float32")
        self.assertEqual(info["allocated_bytes"], 42)
        legacy = FixtureCore()
        with self.assertRaisesRegex(ValueError, "--prepare-inputs requires"):
            start_core_observers(legacy, packet, prepare_inputs=True)
        self.assertFalse(legacy.started)
        self.assertEqual(start_core_observers(legacy, packet), dict(fixture=True))
        self.assertTrue(legacy.started)

    def test_prepared_startup_metadata_is_saved_for_both_routes(self):
        cores = []

        def factory(**options):
            core = PreparedFixtureCore(**options)
            cores.append(core)
            return core

        args = SimpleNamespace(observer_workers=3, observer_execution="process",
            backend="python", core_options={}, callers=4, wait_timeout_s=3., prepare_inputs=True)
        with TemporaryDirectory() as folder:
            report = run_dataset("fixture", packets(1), {}, Path(folder)/"fixture", args,
                core_factory=factory, references=ReferenceRecords(None))
        for route in ("serial", "burst"):
            startup = report["startup"][route]
            self.assertEqual(startup["info"]["allocated_bytes"], 18)
            self.assertTrue(startup["info"]["no_images"])
            self.assertEqual(startup["info"]["submitted_frames"], 0)
            self.assertEqual(startup["input_preparation_request"], dict(enabled=True,
                frame_shape=[2, 3, 3], occlusion_dtype=None))
        self.assertTrue(all(core.closed for core in cores))

    def test_all_frames_and_each_callers_results_are_recorded_with_factory_options(self):
        cores = []

        def factory(**options):
            core = FixtureCore(**options)
            cores.append(core)
            return core

        args = SimpleNamespace(observer_workers=3, observer_execution="process",
            backend="python", core_options={"future_backend": "fixture",
                "observer_granularity": "tile_group", "tile_group_size": 4,
                "diagnostics_level": "minimal"},
            callers=4, wait_timeout_s=3.)
        with TemporaryDirectory() as folder:
            output = Path(folder)/"fixture"
            report = run_dataset("fixture", packets(), {"profile": {"frozen": True}},
                output, args, core_factory=factory, references=ReferenceRecords(None))
            rows = [json.loads(line) for line in (output/"frames.jsonl").read_text().splitlines()]
        self.assertEqual(report["summary"]["frames"], 5)
        self.assertEqual(report["summary"]["serial_burst_bitwise_exact_frames"], 5)
        self.assertEqual(report["summary"]["historical_compared_frames"], 0)
        self.assertEqual(without_tail_metrics(report["summary"]), legacy_summary(rows))
        self.assertEqual(report["retained_full_frame_records"], 0)
        self.assertEqual([value["frames"] for value in report["bursts"]], [4, 1])
        self.assertEqual([row["input_seq"] for row in rows], list(range(5)))
        for core in cores:
            self.assertTrue(core.closed)
            self.assertEqual(core.options["future_backend"], "fixture")
            self.assertEqual(core.options["observer_granularity"], "tile_group")
            self.assertEqual(core.options["tile_group_size"], 4)
            self.assertEqual(core.options["diagnostics_level"], "minimal")
            self.assertEqual(core.options["width_profile"], {"frozen": True})
            self.assertEqual(len(core.calls), 5)
            self.assertEqual({call[0] for call in core.calls}, {f"tiny-{i}" for i in range(5)})
        for row in rows:
            self.assertEqual(row["serial"]["caller_thread_id"], get_ident())
            self.assertNotEqual(row["burst"]["caller_thread_id"], get_ident())
            self.assertEqual(row["burst"]["ordering"]["execution_thread_id"],
                             row["burst"]["caller_thread_id"])
            self.assertEqual(row["burst"]["observer_task_elapsed_ms"]["svd"], .75)
            self.assertNotIn("svd", row["burst"]["stages_elapsed_ms"])
            self.assertGreaterEqual(row["burst"]["caller_thread_cpu_ms"], 0.)

    def test_online_summary_matches_legacy_for_optional_and_worker_series(self):
        measured = dict(call_wall_ms=8., caller_thread_cpu_ms=0., core_total_ms=7.,
            stages_elapsed_ms={"projection": .5, "unavailable": None},
            observer_task_elapsed_ms={"svd": .8}, independent_process=None,
            worker_pipeline=None)
        first = dict(serial=deepcopy(measured), burst=deepcopy(measured),
            comparison=dict(numeric_exact=True, bitwise_exact=True), historical_comparison=None)
        second = deepcopy(first)
        second["comparison"]["bitwise_exact"] = False
        second["historical_comparison"] = True
        second["serial"]["core_total_ms"] = None
        for route in ("serial", "burst"):
            second[route]["call_wall_ms"] = 12.
            second[route]["stages_elapsed_ms"]["late_stage"] = .4
            second[route]["observer_task_elapsed_ms"]["lsd"] = 3.
            second[route]["independent_process"] = dict(copy_ms=1., lane_wait_ms=2.,
                excluded_bool_ms=True, ignored_metadata={"large": "payload"})
            second[route]["worker_pipeline"] = dict(core_total_ms=6.,
                stages_elapsed_ms={"observation": 5., "unavailable": None})
        third = deepcopy(second)
        third["historical_comparison"] = False
        third["burst"]["worker_pipeline"]["core_total_ms"] = None
        rows = [first, second, third]
        accumulator = SummaryAccumulator()
        for row in rows:
            accumulator.add(row)
        self.assertEqual(without_tail_metrics(accumulator.finish()), legacy_summary(rows))
        self.assertEqual(without_tail_metrics(summarize(iter(rows))), legacy_summary(rows))
        self.assertEqual(without_tail_metrics(summarize([])), legacy_summary([]))
        payload = np.zeros((3, 3), np.float32)
        weak = weakref.ref(payload)
        scratch = deepcopy(first)
        scratch["ignored_frame_tree"] = dict(image=payload, diagnostics={"deep": [{"a": 1}]})
        accumulator.add(scratch)
        del scratch, payload
        self.assertIsNone(weak(), "Online summary retained the source frame/diagnostic tree")

    def test_review_runs_after_all_batch_timers_and_selects_sparse_frames(self):
        self.assertTrue(all(review_selected("seven_static", i, 10) for i in range(7)))
        self.assertEqual([i for i in range(20) if review_selected("seven_derived", i, 10)],
                         [0, 5, 9, 10, 15, 19])
        self.assertEqual([i for i in range(10) if review_selected("synthetic", i, 10)], [0, 5, 9])
        cores, reviews = [], []

        def factory(**options):
            core = FixtureCore(**options)
            cores.append(core)
            return core

        def preview(packet, result, destination):
            self.assertEqual(packet.frame_id, result.frame_id)
            reviews.append((destination.name, [len(core.calls) for core in cores]))

        args = SimpleNamespace(observer_workers=3, observer_execution="process",
            backend="python", core_options={}, callers=4, wait_timeout_s=3., review=True,
            live_frames=5)
        with TemporaryDirectory() as folder, patch(
                "scripts.benchmarks.benchmark_independent_latency.save_review", side_effect=preview):
            output = Path(folder)/"review"
            report = run_dataset("seven_static", packets(), {}, output, args,
                core_factory=factory, references=ReferenceRecords(None))
            rows = [json.loads(line) for line in (output/"frames.jsonl").read_text().splitlines()]
        self.assertEqual([counts for _, counts in reviews], [[4, 4]]*4+[[5, 5]])
        self.assertEqual([row["review_image"] for row in rows],
                         [f"review/{i:06d}.jpg" for i in range(5)])
        self.assertEqual(without_tail_metrics(report["summary"]), legacy_summary(rows))

    def test_tail_percentile_is_local_and_slow_runs_use_source_order(self):
        self.assertNotIn("p99", statistics([1., 10., 20.]))
        current = latency_statistics([1., 10., 20.])
        self.assertEqual(current["p99"], float(np.percentile([1., 10., 20.], 99)))
        self.assertIsNone(latency_statistics([])["p99"])
        # Completion order would form a different longest run; source sequence
        # is the only ordering accepted for the published consecutive metric.
        sequence = [6, 0, 3, 1, 5, 4, 2]
        by_source = [12., 11., 9., 10., 8., 11., 12.]
        result = slow_frame_statistics(sequence, [by_source[i] for i in sequence])
        self.assertEqual(result["slow_frames"], 5)
        self.assertEqual(result["slow_ratio"], 5/7)
        self.assertEqual(result["longest_run_frames"], 2)
        self.assertEqual(result["run_length_distribution"], {"1": 1, "2": 2})
        self.assertEqual(result["longest_run_start_input_seq"], 0)
        self.assertEqual(result["longest_run_end_input_seq"], 1)
        for invalid in ([0, 0], [0, 2]):
            with self.assertRaises(ValueError):
                slow_frame_statistics(invalid, [8., 11.])
        empty = slow_frame_statistics([], [])
        self.assertEqual(empty["longest_run_frames"], 0)
        self.assertIsNone(empty["slow_ratio"])

    def test_frame_transport_and_worker_pipeline_are_nested_without_double_counting(self):
        core = FixtureCore()
        core.start_observers()
        packet = next(packets(1))
        _, options = independent_arguments(packet)
        result = core.process_projected(packet.image, packet.frame_id,
            packet.timestamp_ms, **options)
        worker_timings = deepcopy(result.timings_ms)
        result.timings_ms.update(total=25., frame_lane_wait=3., frame_copy=1.,
            frame_roundtrip=18., frame_validation=.5, frame_send=.2)
        transport = dict(pid=4321, lane_index=2, lane_wait_ms=3., validation_ms=.5,
            copy_ms=1., send_ms=.2, wait_worker_and_return_ms=18.,
            startup_this_call_ms=0., worker_core_ms=12., worker_envelope_ms=13.,
            return_delay_ms=1.1, pool_total_ms=24., worker_pipeline_ms=worker_timings)
        result.diagnostics["independent_process"] = transport
        record = measured_record(result, dict(call_wall_ms=26.,
            caller_thread_cpu_ms=0., caller_thread_id=get_ident()))
        self.assertEqual(record["timing_scope"], "caller_transport_with_worker_pipeline_nested")
        self.assertEqual(record["independent_process"]["pid"], 4321)
        self.assertEqual(record["stages_elapsed_ms"]["frame_roundtrip"], 18.)
        self.assertAlmostEqual(record["stages_elapsed_ms"]["other_elapsed"], 2.3)
        self.assertAlmostEqual(sum(value for value in record["stages_elapsed_ms"].values()
                                  if value is not None), 25.)
        self.assertNotIn("observation_after_resource_wait_elapsed", record["stages_elapsed_ms"])
        self.assertEqual(record["worker_pipeline"]["core_total_ms"], 12.)
        self.assertEqual(record["worker_pipeline"]["stages_elapsed_ms"]["other_elapsed"], 2.)
        self.assertEqual(record["worker_pipeline"]["stages_elapsed_ms"][
            "observation_after_resource_wait_elapsed"], 4.)
        self.assertTrue(all(value is None for value in record["stages_thread_cpu_ms"].values()))
        transport["worker_pipeline_ms"]["total"] = 99.
        self.assertEqual(record["independent_process"]["worker_pipeline_ms"]["total"], 12.)
        summary = summarize([dict(serial=record, burst=record,
            comparison=dict(numeric_exact=True, bitwise_exact=True),
            historical_comparison=None)])
        self.assertEqual(summary["burst"]["worker_pipeline"]["frames"], 1)
        self.assertEqual(summary["burst"]["worker_pipeline"]["core_total_ms"]["mean"], 12.)
        self.assertEqual(summary["burst"]["independent_process_ms"]["return_delay_ms"]["mean"], 1.1)

    def test_missing_worker_stage_timers_remain_unavailable(self):
        report = elapsed_breakdown(dict(total=7., block_observation=4.),
            dict(lane_wait_ms=1., copy_ms=1., wait_worker_and_return_ms=4.))
        self.assertIsNone(report["worker_pipeline"])
        self.assertIsNone(report["stages_elapsed_ms"]["frame_validation"])
        self.assertEqual(report["stages_elapsed_ms"]["other_elapsed"], 1.)

    def test_historical_matching_requires_exact_input_and_detects_output_changes(self):
        sample_input, outputs = {"sha256": "input-hash"}, [{"region_id": "line", "value": 1}]
        with TemporaryDirectory() as folder:
            destination = Path(folder)/"fixture"
            destination.mkdir()
            path = destination/"frames.jsonl"
            row = dict(input_seq=0, input=sample_input, synchronous_outputs=outputs)
            path.write_text(canonical(row)+"\n", encoding="utf-8")
            reference = ReferenceRecords(folder)
            self.assertTrue(reference.match("fixture", 0, sample_input, outputs))
            self.assertEqual(reference._inputs, {0: canonical(sample_input)})
            self.assertEqual(reference._outputs, {0: canonical(outputs)})
            self.assertTrue(all(isinstance(value, str) for value in reference._inputs.values()))
            self.assertFalse(reference.match("fixture", 0, sample_input, []))
            with self.assertRaises(ValueError):
                reference.match("fixture", 0, {"sha256": "changed"}, outputs)
            with self.assertRaises(ValueError):
                reference.match("fixture", 1, sample_input, outputs)
            path.write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                reference.verify()

    def test_factory_and_mode_configuration_are_explicit(self):
        self.assertIs(resolve_factory(f"{__name__}:FixtureCore"), FixtureCore)
        with self.assertRaises(ValueError):
            resolve_factory("FixtureCore")
        args = SimpleNamespace(observer_workers=3, observer_execution="process",
            backend="python", core_options={"processing_mode": "ordered"})
        with self.assertRaises(ValueError):
            core_options(args, None)
        args.core_options = {"estimate_motion": True}
        with self.assertRaises(ValueError):
            core_options(args, None)


if __name__ == "__main__":
    unittest.main()
