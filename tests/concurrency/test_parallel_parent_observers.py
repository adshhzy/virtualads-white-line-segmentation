"""Parallel image observations keep ordered tracking and synchronous ownership."""
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tests.integration.test_full_line import frame, world_arguments, frozen_segmenter, observation
from white_line.full_line import FullLineSegmenter


class ParallelParentObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_serial_and_three_workers_keep_full_outputs_and_cut_state(self):
        with frozen_segmenter(observer_workers=1) as serial, frozen_segmenter(observer_workers=3) as parallel:
            for index in range(5):
                options = dict(world_arguments(), motion_h=np.eye(3), force_cut=index == 3)
                a = serial.process(frame(), index, index * 33., **options)
                b = parallel.process(frame(), index, index * 33., **options)
                self.assertEqual(a.diagnostics['reset_reason'], b.diagnostics['reset_reason'])
                for before, after in zip(a.regions, b.regions):
                    self.assertEqual(before.region_id, after.region_id)
                    self.assertEqual(before.bbox, after.bbox)
                    self.assertEqual(before.diagnostics, after.diagnostics)
                    np.testing.assert_array_equal(before.protection_alpha, after.protection_alpha)
                    np.testing.assert_array_equal(before.geometry.p0, after.geometry.p0)
                    np.testing.assert_array_equal(before.geometry.p1, after.geometry.p1)
            self.assertIsNotNone(parallel._observer_executor)
        self.assertIsNone(parallel._observer_executor)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            parallel.process(frame(), 10, 330., **world_arguments())

    def test_failed_parent_joins_all_readers_and_leaves_history_uncommitted(self):
        with frozen_segmenter(observer_workers=3) as segmenter:
            segmenter.process(frame(), 0, 0., **world_arguments())
            history = {name: geometry.to_dict() for name, geometry in segmenter._history.items()}
            arrived = threading.Barrier(3, timeout=5.)
            finished, lock = [], threading.Lock()

            def failing(image, prior, **kwargs):
                arrived.wait()
                try:
                    if prior.midpoint[0] == 160.:
                        raise RuntimeError('controlled parallel failure')
                    return observation(prior, dx=7.)
                finally:
                    with lock:
                        finished.append(prior.midpoint[0])

            with patch('white_line.full_line.observe_full_line', side_effect=failing):
                with self.assertRaisesRegex(RuntimeError, 'controlled parallel'):
                    segmenter.process(frame(), 1, 33., **world_arguments())
            self.assertEqual(len(finished), 3)
            self.assertEqual(segmenter._frame_id, 0)
            self.assertEqual(history, {name: geometry.to_dict() for name, geometry in segmenter._history.items()})
            # The same ordered frame can be retried; failed observers never
            # outlive process() and cannot read a reused caller frame later.
            segmenter.process(frame(), 1, 33., **world_arguments())

    def test_worker_count_is_bounded_and_close_is_idempotent(self):
        for workers in (True, 0, 4, 1.5):
            with self.assertRaisesRegex(ValueError, 'observer_workers'):
                FullLineSegmenter(observer_workers=workers)
        segmenter = FullLineSegmenter(observer_workers=3)
        segmenter.close()
        segmenter.close()
        self.assertIsNone(segmenter._observer_executor)

    def test_process_mode_keeps_tracking_cut_and_owned_outputs(self):
        with frozen_segmenter() as serial, frozen_segmenter(
                observer_workers=3, observer_execution='process') as parallel:
            parallel.start_observers()
            for index in range(4):
                options = dict(world_arguments(), motion_h=np.eye(3), force_cut=index == 2)
                a = serial.process(frame(), index, index*33., **options)
                b = parallel.process(frame(), index, index*33., **options)
                self.assertEqual(a.diagnostics['reset_reason'], b.diagnostics['reset_reason'])
                self.assertEqual(b.diagnostics['process_observers']['transport'], 'fixed_private_pipes')
                self.assertTrue(b.diagnostics['process_observers']['compact_results'])
                for before, after in zip(a.regions, b.regions):
                    self.assertEqual(before.bbox, after.bbox)
                    np.testing.assert_array_equal(before.protection_alpha, after.protection_alpha)
                    np.testing.assert_array_equal(before.geometry.p0, after.geometry.p0)
                    np.testing.assert_array_equal(before.geometry.p1, after.geometry.p1)
        self.assertIsNone(parallel._process_pool)


if __name__ == '__main__':
    unittest.main()
