"""Small real spawned-process checks; no full-size timing or GPU workloads."""
import json
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import shared_memory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from white_line.block_lsd import observe_full_line
from white_line.observations import LineGeometry
from white_line.observation_preprocessing import prepare_local_observation_frame
from white_line.parallel_observation import ParentProcessPool, _opencv_flags


def scene(shape=(180, 420)):
    frame = np.full((*shape, 3), (30, 90, 40), np.uint8)
    priors = []
    for y in (40, 80, 120):
        cv2.line(frame, (10, y), (shape[1]-10, y+5), (231, 239, 232), 7)
        priors.append(LineGeometry([10., y+2.], [shape[1]-10., y+7.], 7., 7.))
    mask = np.zeros(shape, np.float32)
    mask[20:70, 175:215] = .25
    return frame, mask, priors


class ProcessObservationTests(unittest.TestCase):
    def assert_observation_equal(self, current, reference):
        self.assertEqual(current.confidence, reference.confidence)
        self.assertEqual(current.support, reference.support)
        self.assertEqual(current.residual_px, reference.residual_px)
        if reference.geometry is None:
            self.assertIsNone(current.geometry)
        else:
            self.assertEqual(current.geometry.to_dict(), reference.geometry.to_dict())
        np.testing.assert_array_equal(current.samples, reference.samples)
        np.testing.assert_array_equal(current.weights, reference.weights)
        self.assertEqual(current.width_samples, reference.width_samples)
        for key in ('reason', 'lsd_segments', 'candidate_samples', 'deduplicated_samples'):
            self.assertEqual(current.diagnostics[key], reference.diagnostics[key])

    def assert_names_released(self, names):
        for name in names:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)

    def test_processes_preserve_order_outputs_dtype_reuse_failure_and_cleanup(self):
        frame, mask, priors = scene()
        original_frame, original_mask = frame.copy(), mask.copy()
        threads = cv2.getNumThreads()
        cv2.setNumThreads(1)
        pool = ParentProcessPool(3, backend='python')
        try:
            startup = pool.start()
            self.assertEqual(len({worker['pid'] for worker in startup['workers']}), 3)
            self.assertTrue(all(worker['opencv_threads'] == 1 for worker in startup['workers']))
            self.assertTrue(all(worker['opencv_flags'] == _opencv_flags() for worker in startup['workers']))
            self.assertTrue(all(worker['native_reason'] == 'explicit_python' and
                                worker['native_source_sha256'] is None for worker in startup['workers']))
            self.assertEqual(cv2.getNumThreads(), 1)
            self.assertEqual(pool.start(), startup)
            startup['workers'][0]['opencv_flags']['optimized'] = 'caller changed metadata'
            self.assertNotEqual(pool.start(), startup)
            prepared = prepare_local_observation_frame(frame, occlusion_mask=mask)
            reference = [observe_full_line(frame, prior, prepared=prepared, backend='python') for prior in priors]
            actual = pool.observe(frame, priors, mask, {'backend': 'python'})
            for expected, result in zip(reference, actual):
                self.assert_observation_equal(result, expected)
            self.assertEqual(pool._buffers['mask'].array.dtype, mask.dtype)
            names = [buffer.memory.name for buffer in pool._buffers.values()]
            self.assertEqual(pool.diagnostics['startup_this_call_ms'], 0.)
            self.assertEqual(pool.diagnostics['submitted_jobs'], 3)
            self.assertEqual(pool.diagnostics['joined_jobs'], 3)
            first_pids = {worker['worker_index']: worker['pid'] for worker in pool.diagnostics['workers']}
            self.assertEqual(len(set(first_pids.values())), 3)
            self.assertTrue(all(worker['worker_index'] == worker['parent_index']
                                for worker in pool.diagnostics['workers']))
            self.assertEqual(pool.diagnostics['input_copy_bytes'], frame.nbytes + mask.nbytes)
            self.assertTrue(all(worker['cached_mappings'] == 2 and worker['mapping_opens'] == 2
                                for worker in pool.diagnostics['workers']))
            json.dumps(pool.diagnostics, allow_nan=False)
            # No shared image allocation is replaced on a same-shape replay.
            second = pool.observe(frame, [priors[0], None, priors[2]], mask, {'backend': 'python'})
            self.assertIsNone(second[1])
            self.assert_observation_equal(second[0], reference[0])
            self.assertTrue(all(worker['mapping_opens'] == 2 for worker in pool.diagnostics['workers']))
            self.assertTrue(all(worker['mapping_reused'] for worker in pool.diagnostics['workers']))
            self.assertEqual([worker['parent_index'] for worker in pool.diagnostics['workers']], [0, 2])
            self.assertEqual([worker['worker_index'] for worker in pool.diagnostics['workers']], [0, 1])
            self.assertTrue(all(first_pids[worker['worker_index']] == worker['pid']
                                for worker in pool.diagnostics['workers']))
            self.assertEqual(pool.diagnostics['flush_ms'], 0.)
            self.assertEqual(names, [buffer.memory.name for buffer in pool._buffers.values()])
            np.testing.assert_array_equal(frame, original_frame)
            np.testing.assert_array_equal(mask, original_mask)
            with self.assertRaisesRegex(ValueError, 'tile length'):
                pool.observe(frame, priors, mask, {'tile_length_px': 1, 'backend': 'python'})
            self.assertEqual(pool.diagnostics['status'], 'error')
            self.assertEqual(pool.diagnostics['joined_jobs'], pool.diagnostics['submitted_jobs'])
            # An ordinary observation error drains readers and permits reuse.
            recovered = pool.observe(frame, priors, mask, {'backend': 'python'})
            self.assert_observation_equal(recovered[0], reference[0])
            smaller, _, smaller_priors = scene((150, 320))
            resized = pool.observe(smaller, smaller_priors, None, {'backend': 'python'})
            self.assertEqual(len(resized), 3)
            self.assertEqual(set(pool._buffers), {'frame'})
            self.assertGreater(pool.diagnostics['flush_ms'], 0.)
            self.assertTrue(all(worker['cached_mappings'] == 1 for worker in pool.diagnostics['workers']))
            self.assert_names_released(names)
            names = [buffer.memory.name for buffer in pool._buffers.values()]
        finally:
            pool.close()
            pool.close()
            cv2.setNumThreads(threads)
        self.assert_names_released(names)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            pool.start()

    def test_validation_and_empty_jobs_do_not_start_processes(self):
        for workers in (True, 0, 4, 1.5):
            with self.assertRaises(ValueError):
                ParentProcessPool(workers)
        with self.assertRaisesRegex(ValueError, 'compact_results'):
            ParentProcessPool(compact_results='false')
        frame, mask, priors = scene()
        with ParentProcessPool(2) as pool:
            self.assertEqual(pool.observe(frame, [None, None]), [None, None])
            self.assertEqual(pool._processes, [])
            self.assertEqual(pool._buffers, {})
            with self.assertRaisesRegex(ValueError, 'at most three'):
                pool.observe(frame, priors + [None])
            with self.assertRaisesRegex(ValueError, 'occlusion_mask'):
                pool.observe(frame, priors, np.full(mask.shape, np.nan))
            with self.assertRaisesRegex(ValueError, 'Shared image inputs'):
                pool.observe(frame, priors, observer_options={'prepared': object()})
            self.assertEqual(pool._processes, [])

    def test_concurrent_entry_is_rejected_before_touching_buffers(self):
        pool = ParentProcessPool()
        frame, _, priors = scene()
        pool._lock.acquire()
        try:
            for call in (pool.start, lambda: pool.observe(frame, priors), pool.close):
                with self.assertRaisesRegex(RuntimeError, 'concurrent'):
                    call()
            self.assertEqual(pool._buffers, {})
        finally:
            pool._lock.release()
            pool.close()

    def test_cleanup_attempts_every_owned_buffer_and_reports_failure(self):
        closed = []

        def failed_close():
            closed.append('failed')
            raise BufferError('retained shared-memory view')

        pool = ParentProcessPool()
        pool._buffers = {'frame': SimpleNamespace(close=failed_close),
                         'mask': SimpleNamespace(close=lambda: closed.append('remaining'))}
        with self.assertRaisesRegex(BufferError, 'retained'):
            pool.close()
        self.assertEqual(closed, ['failed', 'remaining'])
        self.assertEqual(pool._buffers, {})
        pool.close()

    def test_broken_worker_is_joined_before_failure_returns(self):
        frame, mask, priors = scene()
        pool = ParentProcessPool(2, backend='python')
        try:
            pool.observe(frame, priors, mask)
            names = [buffer.memory.name for buffer in pool._buffers.values()]
            victim = pool._processes[0]
            victim.terminate()
            victim.join(timeout=10.)
            with self.assertRaises(BrokenProcessPool):
                pool.observe(frame, priors, mask)
            self.assertEqual(pool._processes, [])
            self.assertTrue(pool._broken)
            with self.assertRaisesRegex(RuntimeError, 'broken worker'):
                pool.observe(frame, priors, mask)
        finally:
            pool.close()
        self.assert_names_released(names)

    def test_compact_results_preserve_complete_fit_and_diagnostics(self):
        frame, mask, priors = scene()
        prepared = prepare_local_observation_frame(frame, occlusion_mask=mask)
        expected = [observe_full_line(frame, prior, prepared=prepared, backend='python') for prior in priors]
        with ParentProcessPool(2, backend='python', compact_results=True) as pool:
            results = pool.observe(frame, priors, mask)
            for current, reference in zip(results, expected):
                self.assertIsNotNone(current.geometry)
                self.assertEqual(current.geometry.to_dict(), reference.geometry.to_dict())
                for key in ('confidence', 'support', 'residual_px'):
                    self.assertEqual(getattr(current, key), getattr(reference, key))
                self.assertEqual({key: value for key, value in current.diagnostics.items() if key != 'timings_ms'},
                                 {key: value for key, value in reference.diagnostics.items() if key != 'timings_ms'})
                self.assertGreater(len(reference.samples), 0)
                self.assertGreater(len(reference.width_samples), 0)
                self.assertEqual(current.samples.shape, (0, 2))
                self.assertEqual(current.weights.shape, (0,))
                self.assertEqual(current.width_samples, [])
            self.assertTrue(pool.diagnostics['compact_results'])
            for worker in pool.diagnostics['workers']:
                self.assertEqual(worker['returned_samples'], 0)
                self.assertEqual(worker['returned_width_samples'], 0)
                self.assertGreaterEqual(worker['queue_delay_ms'], 0.)
                self.assertGreaterEqual(worker['return_delay_ms'], 0.)
                self.assertGreater(worker['result_ready_counter'], 0.)


if __name__ == '__main__':
    unittest.main()
