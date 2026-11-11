from threading import Event, Thread
from time import sleep
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from white_line.ordered_pipeline import OrderedPipeline


class OrderedPipelineTests(unittest.TestCase):
    def test_worker_does_not_unmap_shared_storage_while_prepare_is_active(self):
        from scripts.integration.check_realtime_pipeline import FixtureWorker
        worker=FixtureWorker.__new__(FixtureWorker)
        worker.closed=False
        worker.prepare_idle=SimpleNamespace(is_set=lambda:False,wait=lambda timeout:False)
        worker.arrays={"frame":np.zeros((2,2,3),np.uint8)}
        calls=[]
        worker.abort=lambda:calls.append("abort_only")
        worker.block=SimpleNamespace(close=lambda:calls.append("unsafe_unmap"))
        with self.assertRaisesRegex(TimeoutError,"before prepare has stopped"):
            worker.close()
        self.assertEqual(calls,["abort_only"])
        self.assertIn("frame",worker.arrays)
        self.assertFalse(worker.closed)

    def test_owned_interpreter_tree_abort_includes_windows_venv_child(self):
        from scripts.integration.check_realtime_pipeline import terminate_owned_process_tree
        process = subprocess.Popen([sys.executable, '-u', '-c',
            'import time; print("ready", flush=True); time.sleep(30)'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(process.stdout.readline().strip(), 'ready')
            terminate_owned_process_tree(process)
            process.wait(timeout=5.)
            self.assertIsNotNone(process.poll())
            self.assertEqual(process.stdout.read(), '')  # Child also released its inherited pipe.
        finally:
            if process.poll() is None:
                terminate_owned_process_tree(process)
                process.wait(timeout=5.)
            process.stdout.close()
            process.stderr.close()

    def test_driver_uses_completion_intervals_and_measured_overlap(self):
        from scripts.integration.check_realtime_pipeline import summarize_trace
        rows=[]
        for i,(ps,pe,rs,re) in enumerate([(0.,.02,.021,.05),(.02,.04,.05,.08)]):
            rows.append(dict(prepare_start_s=ps,prepare_end_s=pe,render_start_s=rs,render_end_s=re,
                arrival_to_output_ms=(re-i/30.)*1000.,admission_delay_ms=0.,ready_wait_ms=(rs-pe)*1000.,
                capacity_wait_ms=0.,prepare_ms=(pe-ps)*1000.,render_ms=(re-rs)*1000.,cpu_process_ms=10.,renderer_call_ms=20.))
        result=summarize_trace(dict(rows=rows,duration_s=.081,counters={},target_fps=30.))
        self.assertAlmostEqual(result['steady_output_fps'],1/.03)
        self.assertAlmostEqual(result['completion_fps_including_fill'],2/.08)
        self.assertAlmostEqual(result['measured_cpu_gpu_interval_overlap_ms'],19.)

    def test_trace_is_bounded_and_cumulative_counts_survive_eviction(self):
        pipeline = OrderedPipeline(lambda i: i, lambda i: i, trace_limit=3)
        result = pipeline.run(range(20))
        self.assertEqual(result["counters"]["rendered"], 20)
        self.assertEqual([r["sequence"] for r in result["rows"]], [17, 18, 19])
        self.assertEqual(result["trace_evicted"], 17)
        result = OrderedPipeline(lambda i: i, lambda i: i, trace_limit=0).run(range(4))
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["counters"]["rendered"], 4)

    def test_unjoined_callback_poisoned_pipeline_cannot_be_reused(self):
        entered, stop, release, exited = Event(), Event(), Event(), Event()

        def prepare(i):
            entered.set()
            release.wait(1.)
            exited.set()
            return i

        pipeline = OrderedPipeline(prepare, lambda i: i, join_timeout=.01)
        trigger = Thread(target=lambda: (entered.wait(1.), stop.set()))
        trigger.start()
        try:
            with self.assertRaisesRegex(TimeoutError, "bounded callback"):
                pipeline.run([0], stop_event=stop)
            with self.assertRaisesRegex(RuntimeError, "poisoned"):
                pipeline.run([])
        finally:
            release.set()
            self.assertTrue(exited.wait(1.))
            trigger.join(1.)
        for timeout in (float('nan'), float('inf'), 0.):
            with self.assertRaisesRegex(ValueError, "finite and positive"):
                OrderedPipeline(lambda i: i, lambda i: i, join_timeout=timeout)

    def test_two_leases_one_ready_and_real_overlap_preserve_order(self):
        rendering, second_prepared, release_render = Event(), Event(), Event()
        prepared, outputs, errors = [], [], []

        def prepare(i):
            prepared.append(i)
            if i == 1:
                self.assertTrue(rendering.wait(1.))
                second_prepared.set()
            return i

        def render(i):
            if i == 0:
                rendering.set()
                self.assertTrue(release_render.wait(1.))
            return i

        pipeline = OrderedPipeline(prepare, render)

        def work():
            try:
                pipeline.run(range(5), on_output=lambda i, x, row: outputs.append(x))
            except BaseException as error:
                errors.append(error)

        thread = Thread(target=work)
        thread.start()
        try:
            self.assertTrue(second_prepared.wait(1.))
            self.assertEqual(prepared, [0, 1])  # CPU cannot admit a third packet.
        finally:
            release_render.set()
            thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(outputs, list(range(5)))
        stats = pipeline.last_run
        self.assertTrue(stats["completed"])
        self.assertTrue(stats["producer_joined"])
        self.assertEqual(stats["counters"]["max_in_flight"], 2)
        self.assertEqual(stats["counters"]["max_ready"], 1)
        self.assertEqual(stats["counters"]["in_flight"], 0)
        a, b = stats["rows"][:2]
        self.assertLess(b["prepare_end_s"], a["render_end_s"])
        self.assertLess(a["render_start_s"], b["prepare_end_s"])

    def test_owned_packets_survive_source_overwrite_and_outputs_are_independent(self):
        scratch = np.zeros((4, 5), np.uint8)
        outputs = []

        def prepare(i):
            scratch.fill(i)
            return {"image": scratch.copy(), "alpha": np.full((4, 5), i, np.float32),
                    "metadata": {"frame_id": i}}

        def render(packet):
            sleep(.001)
            i = packet["metadata"]["frame_id"]
            self.assertTrue(np.all(packet["image"] == i))
            self.assertTrue(np.all(packet["alpha"] == i))
            return packet["image"].copy()

        pipeline = OrderedPipeline(prepare, render)
        result = pipeline.run(range(6), on_output=lambda i, output, row: outputs.append(output))
        scratch.fill(255)
        for i, output in enumerate(outputs):
            self.assertTrue(np.all(output == i))
            self.assertFalse(np.shares_memory(output, scratch))
            self.assertTrue(all(not np.shares_memory(output, earlier) for earlier in outputs[:i]))
        self.assertEqual(result["counters"]["discarded"], 0)

    def test_paced_arrivals_do_not_move_when_rendering_is_slow(self):
        pipeline = OrderedPipeline(lambda i: i, lambda i: (sleep(.005), i)[1])
        result = pipeline.run(range(6), fps=1000.)
        rows = result["rows"]
        self.assertEqual([r["arrival_s"] for r in rows], [i / 1000. for i in range(6)])
        self.assertGreater(rows[-1]["admission_delay_ms"], 5.)
        self.assertGreater(rows[-1]["arrival_to_output_ms"], rows[0]["arrival_to_output_ms"] + 10.)
        self.assertEqual(result["counters"]["rendered"], 6)

    def test_render_error_interrupts_blocked_prepare_and_releases_every_lease(self):
        entered, abort_event = Event(), Event()
        abort_calls = []

        def prepare(i):
            if i == 1:
                entered.set()
                self.assertTrue(abort_event.wait(1.))
            return i

        def render(i):
            self.assertTrue(entered.wait(1.))
            raise ValueError("renderer failed")

        def abort():
            abort_calls.append(True)
            abort_event.set()

        pipeline = OrderedPipeline(prepare, render, on_abort=abort)
        with self.assertRaisesRegex(ValueError, "renderer failed"):
            pipeline.run(range(10))
        self.assertEqual(abort_calls, [True])
        self.assertTrue(pipeline.last_run["producer_joined"])
        self.assertEqual(pipeline.last_run["counters"]["in_flight"], 0)

    def test_prepare_error_is_reported_and_pending_packets_drained(self):
        def prepare(i):
            if i == 1:
                raise RuntimeError("CPU worker failed")
            return i
        pipeline = OrderedPipeline(prepare, lambda i: i)
        with self.assertRaisesRegex(RuntimeError, "CPU worker failed"):
            pipeline.run(range(4))
        self.assertTrue(pipeline.last_run["producer_joined"])
        self.assertEqual(pipeline.last_run["counters"]["in_flight"], 0)
        self.assertTrue(pipeline.last_run["counters"]["abort_called"])

    def test_stop_from_consumer_cancels_and_joins_without_dropping_successful_outputs(self):
        stop = Event()
        outputs = []
        pipeline = OrderedPipeline(lambda i: i, lambda i: i)

        def consume(i, output, row):
            outputs.append(output)
            stop.set()

        result = pipeline.run(range(100), stop_event=stop, on_output=consume)
        self.assertFalse(result["completed"])
        self.assertEqual(outputs, [0])
        self.assertTrue(result["producer_joined"])
        self.assertEqual(result["counters"]["in_flight"], 0)


if __name__ == "__main__":
    unittest.main()
