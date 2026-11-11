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


class IndependentIngressTests(unittest.TestCase):
    def test_independent_frames_run_on_own_threads_without_sequence_or_reference_wait(self):
        core, results, errors = Core(), {}, {}
        core.block_frame = 90
        with SynchronousOrderedSegmenter(core, processing_mode='independent',
                max_reorder=0, max_in_flight=1, wait_timeout_s=.001) as wrapper:
            active = launch(wrapper, 90, results, errors, shot=8)
            self.assertTrue(core.entered.wait(3.))
            try:
                later = launch(wrapper, 3, results, errors, shot=1,
                    motion_h='provided motion', motion_from_input_seq=999)
                join_all(self, [later])
                self.assertEqual(errors, {})
                self.assertIn(3, results)
                self.assertTrue(active.is_alive())
                self.assertEqual(wrapper.snapshot()['independent_active_count'], 1)
                self.assertEqual(wrapper.snapshot()['registered_sequences'], [])
                self.assertEqual(core.max_active, 2)
            finally:
                core.release.set()
            join_all(self, [active])
            for frame_id, result in results.items():
                self.assertIs(result, core.outputs[frame_id])
                call = next(call for call in core.calls if call[0] == frame_id)
                self.assertEqual(call[1], result.diagnostics['ordering']['execution_thread_id'])
                self.assertEqual(call[2]['processing_mode'], 'independent')
                self.assertNotIn('force_cut', call[2])
                ordering = result.diagnostics['ordering']
                self.assertEqual(ordering['admission_wait_ms'], 0.)
                self.assertEqual(ordering['ordering_wait_ms'], 0.)
                self.assertGreaterEqual(ordering['entry_overhead_ms'], 0.)
                self.assertGreaterEqual(ordering['total_ms'], ordering['compute_ms'])
            self.assertEqual(core.calls[1][2]['motion_h'], 'provided motion')
            self.assertIsNone(wrapper.snapshot()['last_successful_input_seq'])
            self.assertIsNone(wrapper.snapshot()['expected_input_seq'])
            self.assertEqual(wrapper.snapshot()['counters']['max_independent_active'], 2)

    def test_optional_metadata_and_projected_entry_do_not_require_a_sequence(self):
        core = Core()
        with SynchronousOrderedSegmenter(core, processing_mode='independent') as wrapper:
            for frame_id in (10, 2, 10):
                result = wrapper.process_projected(object(), frame_id, float(frame_id),
                    priors={'center_midline': 'own projection'})
                self.assertIsNone(result.diagnostics['ordering']['input_seq'])
                self.assertIsNone(result.diagnostics['ordering']['shot_seq'])
                self.assertEqual(result.frame_id, frame_id)
            for metadata in ({'input_seq': True}, {'input_seq': -1},
                             {'shot_seq': '2'}, {'motion_from_input_seq': -1}):
                with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                    wrapper.process(object(), 1, 1., **metadata)
            self.assertEqual(len(core.calls), 3)
            self.assertEqual(wrapper.snapshot()['independent_active_count'], 0)
            json.dumps(wrapper.snapshot(), allow_nan=False)

    def test_mode_changes_require_idle_and_explicit_ordered_start_and_preserve_counts(self):
        core, results, errors = Core(), {}, {}
        with SynchronousOrderedSegmenter(core, first_input_seq=4) as wrapper:
            request(wrapper, 4, shot=2)
            pending = launch(wrapper, 6, results, errors, shot=2)
            wait_received(self, wrapper, 2)
            with self.assertRaisesRegex(RuntimeError, 'registered or active'):
                wrapper.set_processing_mode('independent')
            request(wrapper, 5, shot=2)
            join_all(self, [pending])
            wrapper.set_processing_mode('independent')
            self.assertEqual(wrapper.processing_mode, 'independent')
            self.assertIsNone(wrapper.snapshot()['expected_input_seq'])
            self.assertIsNone(wrapper.snapshot()['last_shot_seq'])
            with self.assertRaises(ValueError):
                wrapper.set_processing_mode('ordered')
            wrapper.process(object(), 100, 3.)
            self.assertEqual(wrapper.snapshot()['counters']['processed'], 4)
            wrapper.set_processing_mode('ordered', first_input_seq=30)
            result = request(wrapper, 30, shot=1, motion_h='stale', motion_from_input_seq=0)
            self.assertTrue(result.diagnostics['ordering']['reset_for_shot'])
            self.assertTrue(core.calls[-1][2]['force_cut'])
            self.assertIsNone(core.calls[-1][2]['motion_h'])
            self.assertNotIn('processing_mode', core.calls[-1][2])
            self.assertEqual(wrapper.snapshot()['expected_input_seq'], 31)
            self.assertEqual(wrapper.snapshot()['counters']['processed'], 5)
            with self.assertRaises(AttributeError):
                wrapper.processing_mode = 'independent'
            with self.assertRaisesRegex(ValueError, 'set_processing_mode'):
                request(wrapper, 31, processing_mode='independent')
            self.assertEqual(wrapper.snapshot()['registered_sequences'], [])
            self.assertEqual(errors, {})

    def test_active_independent_call_prevents_switch_and_close_waits_for_all_readers(self):
        class MultiBlockingCore(Core):
            def __init__(self):
                super().__init__()
                self.ready = {1: Event(), 2: Event()}
                self.release_frames = {1: Event(), 2: Event()}

            def process(self, image, frame_id, timestamp_ms, **kwargs):
                with self.lock:
                    self.active += 1
                try:
                    self.ready[frame_id].set()
                    if not self.release_frames[frame_id].wait(5.):
                        raise AssertionError('Test reader not released')
                    return SimpleNamespace(frame_id=frame_id, diagnostics={})
                finally:
                    with self.lock:
                        self.active -= 1

        core, results, errors = MultiBlockingCore(), {}, {}
        wrapper = SynchronousOrderedSegmenter(core, processing_mode='independent')
        readers = [launch(wrapper, seq, results, errors) for seq in (1, 2)]
        self.assertTrue(all(ready.wait(3.) for ready in core.ready.values()))
        try:
            with self.assertRaisesRegex(RuntimeError, 'registered or active'):
                wrapper.set_processing_mode('ordered', first_input_seq=0)
            closer = Thread(target=wrapper.close)
            closer.start()
            with wrapper._condition:
                self.assertTrue(wrapper._condition.wait_for(lambda: wrapper.snapshot()['closing'], 3.))
            with self.assertRaises(OrderingClosedError):
                wrapper.process(object(), 3, 3.)
            core.release_frames[1].set()
            join_all(self, [readers[0]])
            self.assertFalse(core.closed)
            self.assertTrue(closer.is_alive())
        finally:
            for release in core.release_frames.values():
                release.set()
        join_all(self, readers + [closer])
        self.assertEqual(errors, {})
        self.assertTrue(core.closed)
        self.assertEqual(wrapper.snapshot()['independent_active_count'], 0)
        self.assertTrue(all(item.diagnostics['ordering']['stopped_after_start'] for item in results.values()))
        with self.assertRaises(OrderingClosedError):
            wrapper.set_processing_mode('independent')

    def test_independent_failures_belong_to_their_call_and_do_not_retain_images(self):
        class BorrowedFrame:
            pass
        core = Core()
        wrapper = SynchronousOrderedSegmenter(core, processing_mode='independent', close_core=False)
        core.fail_once.add(7)
        image = BorrowedFrame()
        reference = weakref.ref(image)
        with self.assertRaisesRegex(ValueError, 'controlled core failure'):
            wrapper.process(image, 7, 7.)
        del image
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(wrapper.snapshot()['independent_active_count'], 0)
        self.assertEqual(wrapper.snapshot()['counters']['failed'], 1)
        result = wrapper.process(object(), 2, 2.)
        self.assertEqual(result.frame_id, 2)
        self.assertEqual(wrapper.snapshot()['counters']['processed'], 1)
        self.assertFalse(any(isinstance(value, BaseException) for value in vars(wrapper).values()))
        wrapper.abort('explicit stop')
        with self.assertRaises(OrderingAbortedError):
            wrapper.process(object(), 3, 3.)
        with self.assertRaises(OrderingAbortedError):
            wrapper.set_processing_mode('ordered', first_input_seq=0)
        wrapper.close()
        self.assertFalse(core.closed)

    def test_invalid_modes_and_independent_core_cannot_silently_disable_ordered_wrapper(self):
        for mode in ('none', None, True):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                SynchronousOrderedSegmenter(Core(), processing_mode=mode)
        with self.assertRaises(ValueError):
            SynchronousOrderedSegmenter(Core())
        core = Core()
        core.processing_mode = 'independent'
        with self.assertRaisesRegex(ValueError, 'core whose default'):
            SynchronousOrderedSegmenter(core, first_input_seq=0)
        with SynchronousOrderedSegmenter(core, processing_mode='independent') as wrapper:
            with self.assertRaisesRegex(ValueError, 'core whose default'):
                wrapper.set_processing_mode('ordered', first_input_seq=0)
            self.assertEqual(wrapper.processing_mode, 'independent')


if __name__ == '__main__':
    unittest.main()
