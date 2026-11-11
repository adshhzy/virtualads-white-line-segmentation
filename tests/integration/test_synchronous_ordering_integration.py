"""Real segmentation and temporal state agree with source-ordered execution."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
import unittest

import cv2
import numpy as np

from scripts.benchmarks.benchmark_realtime import compare_results
from tests.integration.test_full_line import frame, frozen_segmenter, priors, world_arguments
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter


def one_line_frame(x):
    image = np.full((240, 320, 3), (27, 88, 31), np.uint8)
    cv2.line(image, (x, 40), (x, 200), (230, 236, 230), 5)
    return image


def wait_registered(adapter, sequence, timeout=5.):
    """Wait for a public state predicate, never for an assumed scheduling delay."""
    deadline, pulse = monotonic() + timeout, Event()
    while sequence not in adapter.snapshot()['registered_sequences']:
        if monotonic() >= deadline:
            raise AssertionError(f'Caller {sequence} was not registered: {adapter.snapshot()}')
        pulse.wait(.001)


class SynchronousOrderingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_late_shot_packets_preserve_single_roi_tracking_and_own_results(self):
        # The raw frame counter and clock restart on the second shot. The
        # separate source input sequence remains continuous across that cut.
        packets = [
            dict(frame_id=100, pts=0., shot=10, scene='shot-a', x=160),
            dict(frame_id=101, pts=33., shot=10, scene='shot-a', x=162),
            dict(frame_id=0, pts=0., shot=11, scene='shot-b', x=166),
            dict(frame_id=1, pts=33., shot=11, scene='shot-b', x=164),
        ]
        for packet in packets:
            packet['image'] = one_line_frame(packet['x'])
        images = [packet['image'].copy() for packet in packets]
        arguments = dict(priors=priors(), parent_priors=priors(y0=20., y1=220.))
        serial = FullLineSegmenter(estimate_motion=False, observer_options={'backend': 'python'})
        core = FullLineSegmenter(estimate_motion=False, observer_options={'backend': 'python'})
        adapter = SynchronousOrderedSegmenter(core, first_input_seq=0)
        callers = ThreadPoolExecutor(max_workers=4)
        expected, actual = {}, {}
        try:
            for sequence, packet in enumerate(packets):
                cut = sequence in (0, 2)
                expected[sequence] = serial.process_projected(
                    packet['image'], packet['frame_id'], packet['pts'],
                    scene_id=packet['scene'], force_cut=cut,
                    motion_h=None if cut else np.eye(3), **arguments)

            def process(sequence):
                packet = packets[sequence]
                return adapter.process_projected(
                    packet['image'], packet['frame_id'], packet['pts'],
                    input_seq=sequence, shot_seq=packet['shot'],
                    motion_from_input_seq=sequence-1 if sequence else None,
                    scene_id=packet['scene'], motion_h=np.eye(3), **arguments)

            # A new shot arrives before either older-shot frame. Registration
            # must not reset the core or reject the late source-ordered frames.
            future_two = callers.submit(process, 2)
            wait_registered(adapter, 2)
            future_one = callers.submit(process, 1)
            wait_registered(adapter, 1)
            self.assertFalse(future_two.done())
            self.assertFalse(future_one.done())
            self.assertIsNone(core._frame_id)
            future_zero = callers.submit(process, 0)
            future_three = callers.submit(process, 3)
            for sequence, future in enumerate((future_zero, future_one, future_two, future_three)):
                actual[sequence] = future.result(timeout=10.)

            for sequence, result in actual.items():
                self.assertEqual(result.frame_id, packets[sequence]['frame_id'])
                self.assertEqual(result.timestamp_ms, packets[sequence]['pts'])
                self.assertEqual(result.scene_id, packets[sequence]['scene'])
                self.assertEqual(result.diagnostics['ordering']['input_seq'], sequence)
                self.assertTrue(compare_results(expected[sequence], result)['bitwise_exact'])
                np.testing.assert_array_equal(packets[sequence]['image'], images[sequence])
            self.assertTrue(actual[1].diagnostics['parents']['center_midline']['history_used'])
            self.assertFalse(actual[2].diagnostics['parents']['center_midline']['history_used'])
            self.assertEqual(actual[2].diagnostics['reset_reason'], 'forced_cut')
            self.assertEqual(core._frame_id, 1)
        finally:
            adapter.close()
            callers.shutdown(wait=True, cancel_futures=True)
            serial.close()

    def test_real_core_validation_failure_can_retry_without_advancing_later_frame(self):
        core = frozen_segmenter(observer_options={'backend': 'python'})
        adapter = SynchronousOrderedSegmenter(core, first_input_seq=20)
        callers = ThreadPoolExecutor(max_workers=2)
        try:
            later = callers.submit(adapter.process, frame(), 101, 33.,
                input_seq=21, shot_seq=1, motion_h=np.eye(3),
                motion_from_input_seq=20, **world_arguments())
            wait_registered(adapter, 21)
            with self.assertRaisesRegex(ValueError, 'nonsingular'):
                adapter.process(frame(), 100, 0., input_seq=20, shot_seq=1,
                    **world_arguments(np.zeros((3, 3))))
            self.assertIsNone(core._frame_id)
            self.assertFalse(later.done())
            self.assertEqual(adapter.snapshot()['expected_input_seq'], 20)
            first = adapter.process(frame(), 100, 0., input_seq=20, shot_seq=1,
                **world_arguments())
            second = later.result(timeout=10.)
            self.assertEqual((first.frame_id, second.frame_id), (100, 101))
            self.assertEqual(core._frame_id, 101)
            self.assertEqual(adapter.snapshot()['expected_input_seq'], 22)
            self.assertTrue(second.diagnostics['parents']['center_midline']['history_used'])
        finally:
            adapter.close()
            callers.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    unittest.main()
