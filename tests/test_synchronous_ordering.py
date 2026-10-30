"""Concurrency, source order and failure ownership for synchronous ingress."""
from itertools import permutations
import gc
import json
from threading import Event, Lock, Thread, get_ident
from types import SimpleNamespace
import unittest
import weakref

from white_line.synchronous_ordering import (SynchronousOrderedSegmenter,
    DuplicateFrameError, ReorderWindowError, MotionReferenceError,
    OrderingAbortedError, OrderingClosedError, OrderingTimeoutError)


class Core:
    def __init__(self):
        self.calls, self.outputs, self.closed = [], {}, False
        self.active, self.max_active = 0, 0
        self.lock = Lock()
        self.entered, self.release = Event(), Event()
        self.block_frame = None
        self.fail_once = set()

    def process(self, image, frame_id, timestamp_ms, **kwargs):
        with self.lock:
            if self.closed:
                raise AssertionError('Core was closed while processing')
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append((frame_id, get_ident(), kwargs))
            if frame_id == self.block_frame:
                self.entered.set()
                if not self.release.wait(5.):
                    raise AssertionError('Test core was not released')
            if frame_id in self.fail_once:
                self.fail_once.remove(frame_id)
                raise ValueError('controlled core failure')
            result = SimpleNamespace(frame_id=frame_id, timestamp_ms=timestamp_ms,
                diagnostics={'core': 'unchanged'}, identity=object())
            self.outputs[frame_id] = result
            return result
        finally:
            with self.lock:
                self.active -= 1

    process_projected = process

    def close(self):
        if self.active:
            raise AssertionError('Core closed before its last reader returned')
        self.closed = True


def request(ordered, sequence, *, shot=0, **kwargs):
    return ordered.process(object(), sequence, sequence*1000./30,
        input_seq=sequence, shot_seq=shot, **kwargs)


def launch(ordered, sequence, results, errors, **kwargs):
    def run():
        try:
            results[sequence] = request(ordered, sequence, **kwargs)
        except BaseException as error:
            errors[sequence] = error
    thread = Thread(target=run, name=f'sync-ordering-test-{sequence}')
    thread.start()
    return thread


def wait_received(test, ordered, count):
    # Condition readiness has no fixed sleeps and works even if a fast frame
    # has already completed before the test sees its registered sequence.
    with ordered._condition:
        test.assertTrue(ordered._condition.wait_for(
            lambda: ordered.snapshot()['counters']['received'] >= count, timeout=3.))


def join_all(test, threads):
    for thread in threads:
        thread.join(5.)
        test.assertFalse(thread.is_alive(), thread.name)


class SynchronousOrderingTests(unittest.TestCase):
    def test_all_four_frame_permutations_execute_on_each_own_caller_in_source_order(self):
        for arrival in permutations(range(4)):
            with self.subTest(arrival=arrival):
                core, results, errors, threads = Core(), {}, {}, []
                with SynchronousOrderedSegmenter(core, first_input_seq=0) as ordered:
                    for received, sequence in enumerate(arrival, 1):
                        threads.append(launch(ordered, sequence, results, errors))
                        wait_received(self, ordered, received)
                    join_all(self, threads)
                    self.assertEqual(errors, {})
                    self.assertEqual([call[0] for call in core.calls], list(range(4)))
                    self.assertEqual(core.max_active, 1)
                    for sequence, result in results.items():
                        self.assertIs(result, core.outputs[sequence])
                        self.assertEqual(result.frame_id, sequence)
                        self.assertEqual(result.diagnostics['ordering']['execution_thread_id'],
                            next(thread.ident for thread in threads if thread.name.endswith('-'+str(sequence))))
                        self.assertEqual(result.diagnostics['core'], 'unchanged')
                    state = ordered.snapshot()
                    self.assertEqual(state['expected_input_seq'], 4)
                    self.assertEqual(state['registered_sequences'], [])
                    json.dumps(state, allow_nan=False)
                self.assertTrue(core.closed)

    def test_expected_request_has_reserved_admission_even_if_future_slot_fills_first(self):
        core, results, errors, threads = Core(), {}, {}, []
        with SynchronousOrderedSegmenter(core, first_input_seq=0, max_in_flight=2) as ordered:
            for received, sequence in enumerate((3, 1, 2, 0), 1):
                threads.append(launch(ordered, sequence, results, errors))
                wait_received(self, ordered, received)
            join_all(self, threads)
            self.assertEqual(errors, {})
            self.assertEqual([call[0] for call in core.calls], [0, 1, 2, 3])
            self.assertLessEqual(ordered.snapshot()['counters']['max_admitted'], 2)

    def test_ordered_backlog_is_not_misclassified_as_disordered_receipt(self):
        core, results, errors, threads = Core(), {}, {}, []
        core.block_frame = 0
        with SynchronousOrderedSegmenter(core, first_input_seq=0,
                max_reorder=0, max_in_flight=2) as ordered:
            threads.append(launch(ordered, 0, results, errors))
            self.assertTrue(core.entered.wait(3.))
            try:
                for sequence in range(1, 9):
                    threads.append(launch(ordered, sequence, results, errors))
                    wait_received(self, ordered, sequence+1)
                self.assertEqual(ordered.snapshot()['next_missing_input_seq'], 9)
                self.assertLessEqual(ordered.snapshot()['admitted_count'], 2)
            finally:
                core.release.set()
            join_all(self, threads)
            self.assertEqual(errors, {})
            self.assertEqual([call[0] for call in core.calls], list(range(9)))
            self.assertLessEqual(ordered.snapshot()['counters']['max_admitted'], 2)

    def test_core_failure_pauses_sequence_and_same_input_can_be_retried(self):
        core, results, errors = Core(), {}, {}
        core.fail_once.add(1)
        with SynchronousOrderedSegmenter(core, first_input_seq=0) as ordered:
            later = launch(ordered, 2, results, errors)
            wait_received(self, ordered, 1)
            request(ordered, 0)
            with self.assertRaisesRegex(ValueError, 'controlled core failure'):
                request(ordered, 1)
            self.assertEqual(ordered.snapshot()['expected_input_seq'], 1)
            self.assertTrue(later.is_alive())
            request(ordered, 1)
            join_all(self, [later])
            self.assertEqual(errors, {})
            self.assertEqual([call[0] for call in core.calls], [0, 1, 1, 2])
            self.assertEqual(ordered.snapshot()['counters']['processed'], 3)
            self.assertIsInstance(ordered.snapshot()['last_failure']['message'], str)

    def test_cut_metadata_is_applied_at_execution_and_motion_reference_is_checked(self):
        core, results, errors = Core(), {}, {}
        with SynchronousOrderedSegmenter(core, first_input_seq=10) as ordered:
            later = launch(ordered, 11, results, errors, shot=2,
                scene_id='main-camera', motion_h=object(), motion_from_input_seq=999)
            wait_received(self, ordered, 1)
            request(ordered, 10, shot=1, scene_id='main-camera', motion_h=object())
            join_all(self, [later])
            self.assertEqual(errors, {})
            self.assertTrue(all(call[2]['force_cut'] for call in core.calls))
            self.assertTrue(all(call[2]['motion_h'] is None for call in core.calls))
            with self.assertRaisesRegex(MotionReferenceError, 'last successful input 11'):
                request(ordered, 12, shot=2, scene_id='main-camera',
                    motion_h=object(), motion_from_input_seq=10)
            self.assertEqual(len(core.calls), 2)
            result = request(ordered, 12, shot=2, scene_id='main-camera',
                motion_h=object(), motion_from_input_seq=11)
            self.assertFalse(result.diagnostics['ordering']['reset_requested'])
            with self.assertRaisesRegex(ValueError, 'shot_seq must not decrease'):
                request(ordered, 13, shot=1)
            self.assertEqual(ordered.snapshot()['expected_input_seq'], 13)

    def test_duplicates_window_violation_and_explicit_first_sequence_never_skip(self):
        core, results, errors = Core(), {}, {}
        with SynchronousOrderedSegmenter(core, first_input_seq=100) as ordered:
            later = launch(ordered, 103, results, errors)
            wait_received(self, ordered, 1)
            with self.assertRaises(DuplicateFrameError):
                request(ordered, 103)
            with self.assertRaises(ReorderWindowError):
                request(ordered, 104)
            self.assertEqual(ordered.snapshot()['expected_input_seq'], 100)
            for sequence in (100, 101, 102):
                request(ordered, sequence)
            join_all(self, [later])
            with self.assertRaises(DuplicateFrameError):
                request(ordered, 100)
            self.assertEqual(errors, {})
            self.assertEqual([call[0] for call in core.calls], [100, 101, 102, 103])

    def test_wait_timeout_aborts_all_waiters_without_processing_later_frames(self):
        core, results, errors = Core(), {}, {}
        with SynchronousOrderedSegmenter(core, first_input_seq=0, wait_timeout_s=.03) as ordered:
            waiting = launch(ordered, 1, results, errors)
            wait_received(self, ordered, 1)
            join_all(self, [waiting])
            self.assertIsInstance(errors[1], OrderingTimeoutError)
            with self.assertRaises(OrderingTimeoutError):
                request(ordered, 0)
            self.assertEqual(core.calls, [])
            self.assertEqual(ordered.snapshot()['expected_input_seq'], 0)

    def test_close_wakes_waiters_and_waits_active_before_closing_core(self):
        core, results, errors = Core(), {}, {}
        core.block_frame = 0
        ordered = SynchronousOrderedSegmenter(core, first_input_seq=0)
        active = launch(ordered, 0, results, errors)
        self.assertTrue(core.entered.wait(3.))
        waiting = launch(ordered, 1, results, errors)
        wait_received(self, ordered, 2)
        closer = Thread(target=ordered.close)
        closer.start()
        with ordered._condition:
            self.assertTrue(ordered._condition.wait_for(lambda: ordered.snapshot()['closing'], 3.))
        join_all(self, [waiting])
        self.assertIsInstance(errors[1], OrderingClosedError)
        self.assertFalse(core.closed)
        self.assertTrue(closer.is_alive())
        core.release.set()
        join_all(self, [active, closer])
        self.assertIn(0, results)
        self.assertNotIn(0, errors)
        self.assertTrue(results[0].diagnostics['ordering']['stopped_after_start'])
        self.assertTrue(core.closed)
        self.assertEqual(ordered.snapshot()['registered_sequences'], [])
        ordered.close()

    def test_abort_errors_are_fresh_instances_and_owned_core_can_remain_open(self):
        core, results, errors = Core(), {}, {}
        ordered = SynchronousOrderedSegmenter(core, first_input_seq=0, close_core=False)
        threads = [launch(ordered, seq, results, errors) for seq in (1, 2)]
        wait_received(self, ordered, 2)
        ordered.abort('upstream did not produce required input 0')
        join_all(self, threads)
        self.assertTrue(all(isinstance(error, OrderingAbortedError) for error in errors.values()))
        self.assertIsNot(errors[1], errors[2])
        self.assertFalse(any(isinstance(value, BaseException) for value in vars(ordered).values()))
        ordered.close()
        self.assertFalse(core.closed)

    def test_borrowed_frames_are_not_retained_after_success_or_failed_call(self):
        class BorrowedFrame:
            pass
        core = Core()
        with SynchronousOrderedSegmenter(core, first_input_seq=0) as ordered:
            image = BorrowedFrame()
            successful_frame = weakref.ref(image)
            ordered.process(image, 0, 0., input_seq=0, shot_seq=0)
            del image
            gc.collect()
            self.assertIsNone(successful_frame())
            core.fail_once.add(1)
            image = BorrowedFrame()
            failed_frame = weakref.ref(image)
            with self.assertRaisesRegex(ValueError, 'controlled core failure'):
                ordered.process(image, 1, 33., input_seq=1, shot_seq=0)
            del image
            gc.collect()
            self.assertIsNone(failed_frame())
            json.dumps(ordered.snapshot(), allow_nan=False)

    def test_projected_route_uses_the_same_synchronous_scheduler(self):
        core = Core()
        with SynchronousOrderedSegmenter(core, first_input_seq=4) as ordered:
            result = ordered.process_projected(object(), 900, 12.5,
                input_seq=4, shot_seq=2, priors={'center_midline': 'provided by caller'})
            self.assertEqual(result.frame_id, 900)
            self.assertEqual(result.diagnostics['ordering']['input_seq'], 4)
            self.assertEqual(core.calls[0][2]['priors'], {'center_midline': 'provided by caller'})

    def test_invalid_configuration_does_not_start_any_thread_or_core(self):
        for options in ({'first_input_seq': True}, {'first_input_seq': -1},
                        {'first_input_seq': 0, 'max_reorder': -1},
                        {'first_input_seq': 0, 'max_in_flight': 0},
                        {'first_input_seq': 0, 'wait_timeout_s': 0},
                        {'first_input_seq': 0, 'wait_timeout_s': float('nan')}):
            with self.assertRaises(ValueError):
                SynchronousOrderedSegmenter(Core(), **options)


if __name__ == '__main__':
    unittest.main()
