"""Real FullLineSegmenter integration for synchronous private frame lanes.

These small-image correctness/lifecycle fixtures do not measure performance.
"""
import os
from threading import Barrier, Thread, get_ident
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.benchmarks.benchmark_realtime import compare_results
from tests.integration.test_full_line import (frame, frozen_segmenter, observation, priors,
                                  world_arguments)
from tests.concurrency.test_independent_frames import shifted_input, tracking_state
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter


class IndependentFrameDispatchTests(unittest.TestCase):
    def options(self, **extra):
        result = dict(estimate_motion=False, observer_options={"backend": "python"},
            raster_backend="python")
        result.update(extra)
        return result

    def frozen(self, **extra):
        options = self.options(**extra)
        options.pop("estimate_motion")
        return frozen_segmenter(**options)

    def assert_exact(self, expected, actual):
        comparison = compare_results(expected, actual)
        self.assertTrue(comparison["numeric_exact"], comparison)
        self.assertTrue(comparison["bitwise_exact"], comparison)

    def local_result(self, method, image, fid, pts, *, processing_mode='independent', **arguments):
        with self.frozen(processing_mode=processing_mode) as local:
            return getattr(local, method)(image, fid, pts, force_cut=True, **arguments)

    def assert_dispatch(self, result, workers):
        self.assertEqual(result.diagnostics["processing_mode"], "independent")
        self.assertFalse(result.diagnostics["history_used"])
        self.assertEqual(result.diagnostics["independent_workers"], workers)
        self.assertEqual(result.diagnostics["raster_backend"], "python")
        detail = result.diagnostics["independent_process"]
        self.assertNotEqual(detail["pid"], os.getpid())
        self.assertEqual(detail["worker_independent_workers"], 0)
        self.assertIn("worker_pipeline_ms", detail)
        worker = detail["worker_pipeline_ms"]
        self.assertEqual(result.timings_ms["worker_core"], worker["total"])
        self.assertGreaterEqual(result.timings_ms["total"], detail["pool_total_ms"])
        self.assertGreaterEqual(detail["pool_total_ms"], detail["worker_core_ms"])
        for key in ("block_observation", "protection_raster", "position_tracking"):
            self.assertEqual(result.timings_ms[key], worker[key])
        for key in ("lane_wait_ms", "validation_ms", "copy_ms", "send_ms",
                    "wait_worker_and_return_ms", "return_delay_ms"):
            self.assertGreaterEqual(detail[key], 0.)

    def parallel_calls(self, functions):
        ready = Barrier(len(functions)+1, timeout=15.)
        results, callers, errors = [None]*len(functions), [None]*len(functions), []

        def caller(index):
            try:
                ready.wait()
                callers[index] = get_ident()
                results[index] = functions[index]()
            except BaseException as error:
                errors.append(error)

        threads = [Thread(target=caller, args=(index,)) for index in range(len(functions))]
        for thread in threads:
            thread.start()
        ready.wait()
        for thread in threads:
            thread.join(timeout=15.)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        if errors:
            raise errors[0]
        return results, callers

    def test_world_and_projected_dispatch_match_fresh_independent_local_pixels(self):
        with self.frozen(processing_mode="independent", independent_workers=1) as core:
            core.start_observers(processing_mode="independent")
            before = tracking_state(core)
            image2, arguments2 = shifted_input(2)
            requests = [("process", frame(), 90, 900., world_arguments()),
                ("process", image2, 2, 0., arguments2),
                ("process_projected", frame(), 90, 900., dict(priors=priors(),
                    parent_priors=priors(y0=30., y1=210.)))]
            for method, image, fid, pts, arguments in requests:
                expected = self.local_result(method, image, fid, pts, scene_id="fixture", **arguments)
                actual = getattr(core, method)(image, fid, pts, scene_id="fixture", **arguments)
                self.assert_exact(expected, actual)
                self.assert_dispatch(actual, 1)
                self.assertEqual(tracking_state(core), before)
            self.assertEqual(core._independent_pool.snapshot()["completed"], 3)

    def test_remote_independent_success_and_error_leave_ordered_root_history_unchanged(self):
        with self.frozen(independent_workers=1) as core:
            with patch("white_line.full_line.observe_full_line",
                    side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
                core.process(frame(), 100, 1000., scene_id="ordered", **world_arguments())
            before = tracking_state(core)
            self.assertTrue(core._history)
            expected = self.local_result("process", frame(), 1, 0., scene_id="other", **world_arguments())
            actual = core.process(frame(), 1, 0., scene_id="other", processing_mode="independent",
                **world_arguments())
            self.assert_exact(expected, actual)
            self.assert_dispatch(actual, 1)
            self.assertEqual(tracking_state(core), before)
            with self.assertRaises(ValueError):
                core.process_projected(frame(), 1, 0., priors=priors(),
                    processing_mode="independent", motion_h=np.zeros((3, 3)))
            self.assertEqual(tracking_state(core), before)
            self.assertIsNone(core._independent_pool.snapshot()["broken"])
            resumed = core.process(frame(), 101, 1033., scene_id="ordered", motion_h=np.eye(3),
                **world_arguments())
            self.assertNotIn("independent_process", resumed.diagnostics)
            self.assertTrue(resumed.diagnostics["history_used"])
            self.assertEqual(core._frame_id, 101)

    def test_wrapper_switches_modes_and_concurrent_callers_keep_their_own_results(self):
        core = self.frozen(independent_workers=2)
        adapter = SynchronousOrderedSegmenter(core, first_input_seq=0)
        try:
            with patch("white_line.full_line.observe_full_line",
                    side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
                adapter.process(frame(), 50, 1000., input_seq=0, shot_seq=7,
                    scene_id="old", **world_arguments())
            before = tracking_state(core)
            adapter.set_processing_mode("independent")
            core.start_observers(processing_mode="independent")
            image2, world2 = shifted_input(2)
            requests = [("process", frame(), 7, 0., dict(scene_id="caller-0", **world_arguments())),
                ("process", image2, 3, 0., dict(scene_id="caller-1", **world2)),
                ("process_projected", frame(), 7, 0., dict(scene_id="caller-2", priors=priors())),
                ("process_projected", np.roll(frame(), 3, axis=1), 1, 0.,
                    dict(scene_id="caller-3", priors=priors(x=163.)))]
            expected = [self.local_result(method, image, fid, pts, **options)
                for method, image, fid, pts, options in requests]
            functions = [(lambda request=request: getattr(adapter, request[0])(
                request[1], request[2], request[3], **request[4])) for request in requests]
            results, callers = self.parallel_calls(functions)
            for reference, result, caller in zip(expected, results, callers):
                self.assert_exact(reference, result)
                self.assertEqual(result.frame_id, reference.frame_id)
                self.assertEqual(result.scene_id, reference.scene_id)
                self.assert_dispatch(result, 2)
                self.assertEqual(result.diagnostics["ordering"]["execution_thread_id"], caller)
                self.assertEqual(result.diagnostics["ordering"]["ordering_wait_ms"], 0.)
            self.assertEqual(tracking_state(core), before)
            self.assertEqual(core._independent_pool.snapshot()["completed"], 4)
            adapter.set_processing_mode("ordered", first_input_seq=40)
            expected = self.local_result("process", frame(), 1, 33., processing_mode='ordered',
                                         scene_id="new", **world_arguments())
            actual = adapter.process(frame(), 1, 33., input_seq=40, shot_seq=0,
                scene_id="new", motion_h=np.eye(3), motion_from_input_seq=999, **world_arguments())
            self.assert_exact(expected, actual)
            self.assertFalse(actual.diagnostics["history_used"])
            self.assertNotIn("independent_process", actual.diagnostics)
            self.assertEqual(core._frame_id, 1)
        finally:
            adapter.close()
        adapter.close()
        core.close()
        self.assertTrue(core._closed)

    def test_start_observers_has_fixed_svd_warmup_and_no_image_requests(self):
        parent_flags = cv2.getNumThreads(), cv2.useOptimized()
        core = FullLineSegmenter(**self.options(processing_mode="independent", independent_workers=1))
        try:
            before = tracking_state(core)
            with patch.object(core, "_process_world", side_effect=AssertionError("No warmup image")), \
                    patch.object(core, "_process_image", side_effect=AssertionError("No warmup image")):
                startup = core.start_observers(processing_mode="independent")
            self.assertTrue(startup["started"])
            self.assertIn("no images", startup["startup_scope"])
            self.assertEqual(len(startup["workers"]), 1)
            worker = startup["workers"][0]
            self.assertEqual(worker["numeric_warmup_source"], "fixed_non_image_constants")
            self.assertFalse(worker["image_warmup"])
            self.assertEqual(worker["numeric_warmup_operations"], [dict(name="numpy.linalg.svd",
                input_shape=[8, 2], dtype="float64", full_matrices=False, calls=1),
                dict(name="numpy.linalg.det", input_shape=[2, 2], dtype="float64", calls=1),
                dict(name="numpy.linalg.inv", input_shape=[2, 2], dtype="float64", calls=1),
                dict(name="numpy.unique", input_shape=[3], dtype="int64", calls=1)])
            self.assertEqual(worker["opencv_threads"], 1)
            pool = core._independent_pool
            self.assertEqual(pool.snapshot()["submitted"], 0)
            self.assertEqual(pool.snapshot()["completed"], 0)
            self.assertTrue(all(not lane.buffers for lane in pool._lanes))
            self.assertEqual(tracking_state(core), before)
            self.assertEqual((cv2.getNumThreads(), cv2.useOptimized()), parent_flags)
        finally:
            core.close()
        core.close()
        self.assertTrue(pool.snapshot()["closed"])
        self.assertIsNone(core._independent_pool)
        with self.assertRaises(RuntimeError):
            core.start_observers(processing_mode="independent")
        with self.assertRaises(RuntimeError):
            core.process_projected(frame(), 0, 0., priors=priors())

    def test_freezing_after_projected_dispatch_rebuilds_worker_with_new_profile(self):
        with FullLineSegmenter(**self.options(processing_mode="independent", independent_workers=1)) as core:
            projected = core.process_projected(frame(), 7, 0., priors=priors())
            self.assertIsNone(projected.diagnostics["width_profile"])
            old_pool = core._independent_pool
            self.assertIsNone(old_pool.core_options.get("width_profile"))
            profile = core.freeze_widths(.12)
            self.assertTrue(old_pool.snapshot()["closed"])
            self.assertIsNone(core._independent_pool)
            with FullLineSegmenter(**self.options(width_profile=profile, processing_mode='independent')) as local:
                expected = local.process(frame(), 3, 0., force_cut=True, **world_arguments())
            actual = core.process(frame(), 3, 0., **world_arguments())
            self.assert_exact(expected, actual)
            self.assert_dispatch(actual, 1)
            self.assertIsNot(core._independent_pool, old_pool)
            self.assertEqual(actual.diagnostics["width_profile"], profile)
            self.assertEqual(core._independent_pool.core_options["width_profile"], profile)
            self.assertEqual(core.width_profile, profile)

    def test_default_none_observer_options_can_prestart_and_process_a_frame(self):
        options = dict(estimate_motion=False, raster_backend="python", observer_options=None)
        with FullLineSegmenter(processing_mode="independent", independent_workers=1, **options) as core:
            self.assertTrue(core.start_observers(processing_mode="independent")["started"])
            actual = core.process_projected(frame(), 7, 0., priors=priors())
            with FullLineSegmenter(processing_mode='independent', **options) as local:
                expected = local.process_projected(frame(), 7, 0., priors=priors(), force_cut=True)
            self.assert_exact(expected, actual)
            self.assert_dispatch(actual, 1)

    def test_constructor_rejects_invalid_dispatch_and_raster_settings(self):
        for invalid in (-1, 5, True, 1.5, None, "2"):
            with self.subTest(independent_workers=invalid), self.assertRaises(ValueError):
                FullLineSegmenter(independent_workers=invalid)
        for invalid in ("invalid", "", None, False, 3):
            with self.subTest(raster_backend=invalid), self.assertRaises(ValueError):
                FullLineSegmenter(raster_backend=invalid)
        with FullLineSegmenter(independent_workers=np.int64(2), raster_backend="python") as core:
            self.assertIsNone(core._independent_pool)
        with FullLineSegmenter() as core:
            self.assertEqual(core.independent_workers, 0)
            self.assertEqual(core.raster_backend, "python")


if __name__ == "__main__":
    unittest.main()
