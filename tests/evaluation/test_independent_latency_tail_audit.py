"""Source-order tail metrics and minimal-workload audit correctness fixtures."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from scripts.audits.audit_independent_latency import route_metrics, verify_dataset_summary
from scripts.benchmarks.benchmark_independent_latency import SummaryAccumulator
from scripts.benchmarks.benchmark_realtime import observation_workload


def row(sequence, wall):
    measured = dict(call_wall_ms=wall, caller_thread_cpu_ms=0., core_total_ms=wall-.1,
        stages_elapsed_ms={"work": 5.}, observer_task_elapsed_ms={"lsd": 3., "svd": .5},
        independent_process=None, worker_pipeline=None)
    return dict(input_seq=sequence, serial=deepcopy(measured), burst=deepcopy(measured),
        comparison=dict(numeric_exact=True, bitwise_exact=True), historical_comparison=None)


class IndependentLatencyTailAuditTests(unittest.TestCase):
    def test_streamed_source_order_runs_and_all_tail_summary_fields_are_audited(self):
        walls = [12., 11., 9., 10., 8., 11., 12.]
        completed = [6, 0, 3, 1, 5, 4, 2]
        accumulator = SummaryAccumulator()
        for sequence in completed:
            accumulator.add(row(sequence, walls[sequence]))
        summary = accumulator.finish()
        report = dict(summary=summary, ingress_snapshot={"counters": {
            "processed": len(walls), "failed": 0, "rejected": 0}})
        self.assertEqual(verify_dataset_summary(report, accumulator, "fixture"), summary)
        for route in ("serial", "burst"):
            self.assertEqual(summary[route]["call_wall_at_or_above_10ms_frames"], 5)
            self.assertEqual(summary[route]["call_wall_at_or_above_10ms_ratio"], 5/7)
            self.assertEqual(summary[route]["slow_frames_10ms"]["run_length_distribution"], {"1": 1, "2": 2})
        mutations = (("call_wall_ms", "p95", 999.), ("call_wall_ms", "p99", 999.),
            ("call_wall_ms", "mean", 999.), ("call_wall_ms", "max", 999.),
            (None, "call_wall_at_or_above_10ms_ratio", 0.),
            ("slow_frames_10ms", "longest_run_frames", 9),
            ("slow_frames_10ms", "run_length_distribution", {"1": 5}))
        for category, key, invalid in mutations:
            changed = deepcopy(report)
            target = changed["summary"]["burst"] if category is None else changed["summary"]["burst"][category]
            target[key] = invalid
            with self.subTest(category=category, key=key), self.assertRaisesRegex(ValueError, "summary disagrees"):
                verify_dataset_summary(changed, accumulator, "tampered")
        metrics = route_metrics(summary["burst"], dict(parent_pool_elapsed_ms={}, parent_task_elapsed_ms={}))
        self.assertEqual(metrics["slow_frames_10ms"]["longest_run_frames"], 2)
        self.assertEqual(metrics["deadline_10ms"]["at_or_above_10ms_ratio"], 5/7)
        self.assertFalse(metrics["deadline_10ms"]["p99_below_10ms"])

    def test_summary_rejects_ambiguous_or_duplicate_source_sequences(self):
        for sequences in ((0, 0), (0, 2)):
            accumulator = SummaryAccumulator()
            for sequence in sequences:
                accumulator.add(row(sequence, 11.))
            with self.assertRaises(ValueError):
                accumulator.finish()
        accumulator = SummaryAccumulator()
        first = row(0, 11.)
        del first["input_seq"]
        accumulator.add(first)
        accumulator.add(row(1, 11.))
        with self.assertRaises(ValueError):
            accumulator.finish()

    def test_minimal_workload_uses_actual_counters_and_matches_full_diagnostics(self):
        common = dict(method="block_lsd_weighted_svd", lsd_segments=8, retained_edges=4,
            candidate_samples=12, deduplicated_samples=9, paired_samples=7,
            single_edge_samples=2, duplicate_samples_removed=3, evidence_backend="native",
            native_tiles=2, native_fallback_tiles=0, timings_ms=dict(lsd=1.2, sampling=.3, svd=.2))
        full = dict(common, tiles=[dict(tile_shape=[3, 4], lsd_called=True),
            dict(tile_shape=[4, 4], lsd_called=False)])
        minimal = dict(common, diagnostics_level="minimal", block_count=2, pixel_count=28, lsd_calls=1)
        def workload(observation):
            return observation_workload(SimpleNamespace(diagnostics={"parents": {
                "center_midline": {"observation": observation}}}))
        old, new = workload(full), workload(minimal)
        self.assertEqual(old["totals"], new["totals"])
        self.assertEqual(old["stages_ms"], new["stages_ms"])
        self.assertEqual(new["totals"]["block_count"], 2)
        self.assertEqual(new["totals"]["pixel_count"], 28)
        self.assertEqual(new["totals"]["lsd_calls"], 1)
        self.assertEqual(new["parents"]["center_midline"]["lsd_call_source"], "aggregate")
        unavailable = workload(dict(method="block_lsd_weighted_svd", diagnostics_level="minimal"))
        for key in ("tiles", "block_count", "lsd_calls", "sampled_pixels", "pixel_count"):
            self.assertIsNone(unavailable["totals"][key], key)
        zero = workload(dict(method="block_lsd_weighted_svd", diagnostics_level="minimal",
            block_count=0, pixel_count=0, lsd_calls=0))
        for key in ("tiles", "block_count", "lsd_calls", "sampled_pixels", "pixel_count"):
            self.assertEqual(zero["totals"][key], 0, key)


if __name__ == "__main__":
    unittest.main()
