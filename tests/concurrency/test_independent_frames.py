"""Independent frames preserve pixels while excluding temporal state entirely."""
from copy import deepcopy
from threading import Barrier, Event, Thread, get_ident
import unittest
from unittest.mock import patch

import numpy as np

from scripts.benchmarks.benchmark_realtime import compare_results
from tests.integration.test_full_line import (frame, frozen_segmenter, observation, priors,
                                  world_arguments, H)
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter


def owned_state(value):
    """Exact fingerprints for pose/history arrays, without copying worker locks."""
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, dict):
        return {key: owned_state(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(owned_state(item) for item in value)
    if isinstance(value, set):
        return frozenset(owned_state(item) for item in value)
    if hasattr(value, 'to_dict'):
        return owned_state(value.to_dict())
    return deepcopy(value)


def tracking_state(core):
    names = ('_history', '_covariances', '_covariance_normals', '_last_observed',
             '_frame_id', '_timestamp', '_scene', '_shape', '_mode', '_previous_H',
             '_template', '_warmup_seen', '_warmup_last')
    state = {name: owned_state(getattr(core, name)) for name in names}
    state['width_profile'] = core.width_profile
    state['constructor_processing_mode'] = core.processing_mode
    state['motion_images'] = {
        name: owned_state(getattr(core._motion_model, name))
        for name in ('_previous_small', '_previous_allowed')}
    return state


def shifted_input(dx):
    image = np.roll(frame(), int(dx), axis=1)
    transform = np.array([[1., 0., dx], [0., 1., 0.], [0., 0., 1.]])
    return image, world_arguments(transform @ H)


class IndependentFrameTests(unittest.TestCase):
    def assert_output_exact(self, reference, actual):
        compared = compare_results(reference, actual)
        self.assertTrue(compared['numeric_exact'], compared)
        self.assertTrue(compared['bitwise_exact'], compared)
        for region in actual.regions:
            if region.protection_geometry is not None:
                self.assertEqual(region.protection_geometry.width0,
                                 region.raw_protection_geometry.width0)
                self.assertEqual(region.protection_geometry.width1,
                                 region.raw_protection_geometry.width1)

    def new_world_core(self, **kwargs):
        kwargs.setdefault('observer_options', {'backend': 'python'})
        return frozen_segmenter(**kwargs)

    def fresh_world_result(self, image, frame_id, pts, scene, arguments, *, processing_mode='independent'):
        with self.new_world_core(processing_mode=processing_mode) as fresh:
            return fresh.process(image, frame_id, pts, scene_id=scene,
                force_cut=True, motion_h=np.eye(3), **arguments)

    def run_concurrently(self, functions):
        start = Barrier(len(functions)+1, timeout=10.)
        results, errors = [None] * len(functions), [None] * len(functions)

        def run(index):
            try:
                start.wait()
                results[index] = functions[index]()
            except BaseException as error:
                errors[index] = error

        threads = [Thread(target=run, args=(index,), daemon=True)
                   for index in range(len(functions))]
        for thread in threads:
            thread.start()
        start.wait()
        for thread in threads:
            thread.join(timeout=10.)
        self.assertFalse(any(thread.is_alive() for thread in threads),
                         'Independent callers did not finish')
        for error in errors:
            if error is not None:
                raise error
        return results

    def test_world_constructor_mode_matches_a_fresh_independent_core_for_each_input(self):
        packets = [(90, 900., 'shot-z', 0), (2, 0., 'shot-a', 3),
                   (90, 900., 'shot-z', -2), (2, 0., 'shot-a', 3)]
        with self.new_world_core(processing_mode='independent') as core:
            before = tracking_state(core)
            for frame_id, pts, scene, dx in packets:
                image, arguments = shifted_input(dx)
                expected = self.fresh_world_result(image, frame_id, pts, scene, arguments)
                actual = core.process(image, frame_id, pts, scene_id=scene,
                    motion_h=np.eye(3), **arguments)
                self.assert_output_exact(expected, actual)
                self.assertEqual(actual.frame_id, frame_id)
                self.assertEqual(actual.timestamp_ms, pts)
                self.assertEqual(actual.scene_id, scene)
                self.assertEqual(tracking_state(core), before)

    def test_projected_without_physical_profile_allows_repeated_ids_and_pts(self):
        options = dict(estimate_motion=False, observer_options={'backend': 'python'})
        with FullLineSegmenter(processing_mode='independent', **options) as core:
            before = tracking_state(core)
            for index, x in enumerate((160., 162., 158., 160.)):
                child = priors(x=x)
                parent = priors(x=x, y0=30., y1=210.)
                with FullLineSegmenter(processing_mode='independent', **options) as fresh:
                    expected = fresh.process_projected(frame(), 7, 10., priors=child,
                        parent_priors=parent, scene_id=f'shot-{index % 2}', force_cut=True)
                actual = core.process_projected(frame(), 7, 10., priors=child,
                    parent_priors=parent, scene_id=f'shot-{index % 2}', motion_h=np.eye(3))
                self.assert_output_exact(expected, actual)
                self.assertIsNone(core.width_profile)
                self.assertEqual(tracking_state(core), before)

    def test_independent_override_never_changes_existing_ordered_history(self):
        with self.new_world_core() as core:
            # Build a nonzero image correction so a hidden reset or history
            # write cannot pass by leaving an already-empty dictionary empty.
            with patch('white_line.full_line.observe_full_line',
                       side_effect=lambda image, prior, **kw: observation(prior, dx=5.)):
                core.process(frame(), 100, 1000., scene_id='ordered', **world_arguments())
            before = tracking_state(core)
            with patch.object(core._motion_model, '_motion',
                              side_effect=AssertionError('temporal motion path was used')):
                actual = core.process(frame(), 1, 0., scene_id='unrelated',
                    processing_mode='independent', motion_h=np.eye(3), **world_arguments())
                expected = self.fresh_world_result(frame(), 1, 0., 'unrelated', world_arguments())
                self.assert_output_exact(expected, actual)
                core.process_projected(frame(), 1, 0., priors=priors(),
                    processing_mode='independent', scene_id='another', motion_h=np.eye(3))
            self.assertEqual(tracking_state(core), before)
            with patch('white_line.full_line.observe_full_line',
                       side_effect=RuntimeError('controlled independent evidence failure')):
                with self.assertRaisesRegex(RuntimeError, 'controlled independent'):
                    core.process(frame(), 0, 0., processing_mode='independent', **world_arguments())
            self.assertEqual(tracking_state(core), before)
            self.assertEqual(core.processing_mode, 'ordered')
            # Independent failures/successes cannot make the next ordered input
            # look old or change the source frame used by ordered motion.
            following = core.process(frame(), 101, 1033., scene_id='ordered',
                                     motion_h=np.eye(3), **world_arguments())
            self.assertEqual(following.frame_id, 101)
            self.assertEqual(core._frame_id, 101)

    def test_independent_skips_motion_but_keeps_input_validation_and_widths(self):
        with self.new_world_core(processing_mode='independent') as core:
            before = tracking_state(core)
            with patch.object(core._motion_model, '_motion',
                              side_effect=AssertionError('motion must not run')):
                core.process(frame(), 1, 0., motion_h=np.eye(3), **world_arguments())
                invalid_world = [
                    dict(frame_id=1, timestamp_ms=-1.),
                    dict(frame_id=True, timestamp_ms=0.),
                    dict(frame_id=1, timestamp_ms=float('nan')),
                    dict(frame_id=1, timestamp_ms=0., calibration_confidence=float('nan')),
                    dict(frame_id=1, timestamp_ms=0., motion_h=np.zeros((3, 3))),
                ]
                for options in invalid_world:
                    with self.subTest(options=options), self.assertRaises(ValueError):
                        core.process(frame(), **options, **world_arguments())
                with self.assertRaises(ValueError):
                    core.process(np.zeros((20, 30, 3), np.float32), 1, 0., **world_arguments())
                with self.assertRaises(ValueError):
                    core.process(frame(), 1, 0., **world_arguments(np.zeros((3, 3))))
                with self.assertRaises(ValueError):
                    core.process_projected(frame(), 1, 0., priors={
                        'center_midline': {'endpoints': [[160., 90.], [160., 150.]],
                                           'widths': [-1., 4.]}})
                with self.assertRaises(ValueError):
                    core.process_projected(frame(), 1, 0., priors=priors(),
                                           motion_h=np.zeros((3, 3)))
            self.assertEqual(tracking_state(core), before)

    def test_concurrent_independent_callers_own_their_frame_and_are_repeatable(self):
        packets = []
        for index, (frame_id, pts, dx) in enumerate(((40, 900., 0), (3, 30., 3),
                                                  (40, 900., -2), (1, 0., 5))):
            image, arguments = shifted_input(dx)
            scene = f'caller-{index}'
            expected = self.fresh_world_result(image, frame_id, pts, scene, arguments)
            packets.append((image, frame_id, pts, scene, arguments, expected))
        with self.new_world_core(processing_mode='independent') as core:
            before = tracking_state(core)
            for _ in range(2):
                calls = [lambda packet=packet: core.process(packet[0], packet[1], packet[2],
                    scene_id=packet[3], motion_h=np.eye(3), **packet[4]) for packet in packets]
                results = self.run_concurrently(calls)
                for packet, result in zip(packets, results):
                    self.assert_output_exact(packet[5], result)
                    self.assertEqual((result.frame_id, result.timestamp_ms, result.scene_id),
                                     (packet[1], packet[2], packet[3]))
                self.assertEqual(tracking_state(core), before)

    def test_shared_thread_and_process_observers_are_safe_for_independent_callers(self):
        image, arguments = shifted_input(2.)
        expected = self.fresh_world_result(image, 7, 0., 'shared', arguments)
        for execution in ('thread', 'process'):
            with self.subTest(execution=execution), self.new_world_core(
                    processing_mode='independent', observer_workers=3,
                    observer_execution=execution) as core:
                core.start_observers()
                before = tracking_state(core)
                results = self.run_concurrently([
                    lambda: core.process(image, 7, 0., scene_id='shared', **arguments)
                    for _ in range(3)])
                for result in results:
                    self.assert_output_exact(expected, result)
                self.assertEqual(tracking_state(core), before)

    def test_wrapper_independent_omits_order_metadata_and_switches_back_cleanly(self):
        core = self.new_world_core()
        adapter = SynchronousOrderedSegmenter(core, first_input_seq=0)
        try:
            with patch('white_line.full_line.observe_full_line',
                       side_effect=lambda image, prior, **kw: observation(prior, dx=5.)):
                adapter.process(frame(), 50, 1000., input_seq=0, shot_seq=7,
                                **world_arguments())
            ordered_state = tracking_state(core)
            adapter.set_processing_mode('independent')
            with patch('white_line.full_line.observe_full_line',
                       side_effect=lambda image, prior, **kw: observation(prior, dx=-4.)):
                for frame_id, pts in ((9, 90.), (0, 0.), (9, 90.)):
                    result = adapter.process(frame(), frame_id, pts, scene_id='independent',
                                             motion_h=np.eye(3), **world_arguments())
                    self.assertEqual(result.frame_id, frame_id)
                    self.assertEqual(tracking_state(core), ordered_state)
            with self.assertRaises(ValueError):
                adapter.set_processing_mode('ordered')
            adapter.set_processing_mode('ordered', first_input_seq=100)
            with patch('white_line.full_line.observe_full_line',
                       side_effect=lambda image, prior, **kw: observation(prior, dx=0.)):
                result = adapter.process(frame(), 1, 33., input_seq=100, shot_seq=0,
                    motion_h=np.eye(3), motion_from_input_seq=999, **world_arguments())
                expected = self.fresh_world_result(frame(), 1, 33., 'shot:0', world_arguments(),
                                                   processing_mode='ordered')
            self.assert_output_exact(expected, result)
            self.assertFalse(any(parent['history_used'] for parent in result.diagnostics['parents'].values()))
        finally:
            adapter.close()
        self.assertTrue(core._closed)
        with self.assertRaises(RuntimeError):
            adapter.process(frame(), 1, 33., **world_arguments())

    def test_wrapper_independent_concurrent_calls_and_quiescent_mode_switch(self):
        entered, release, finished, closed = Event(), Event(), Event(), Event()
        core = self.new_world_core()
        adapter = SynchronousOrderedSegmenter(core, processing_mode='independent')
        results, errors = [], []

        def observed(image, prior, **options):
            entered.set()
            if not release.wait(10.):
                raise TimeoutError('test did not release independent observation')
            return observation(prior, dx=1.)

        def caller():
            try:
                results.append(adapter.process(frame(), 3, 0., **world_arguments()))
            except BaseException as error:
                errors.append(error)
            finally:
                finished.set()

        def closer():
            try:
                adapter.close()
            except BaseException as error:
                errors.append(error)
            finally:
                closed.set()

        worker = Thread(target=caller, daemon=True)
        closing = Thread(target=closer, daemon=True)
        try:
            with patch('white_line.full_line.observe_full_line', side_effect=observed):
                worker.start()
                self.assertTrue(entered.wait(10.))
                with self.assertRaises(RuntimeError):
                    adapter.set_processing_mode('ordered', first_input_seq=0)
                closing.start()
                self.assertFalse(closed.wait(.02))
                self.assertFalse(core._closed)
                release.set()
                worker.join(timeout=10.)
                closing.join(timeout=10.)
        finally:
            release.set()
            if worker.ident is not None:
                worker.join(timeout=10.)
            if closing.ident is not None:
                closing.join(timeout=10.)
            adapter.close()
        self.assertTrue(finished.is_set())
        self.assertTrue(closed.is_set())
        self.assertFalse(errors, errors)
        self.assertEqual(results[0].frame_id, 3)

    def test_bad_processing_modes_are_explicit_errors(self):
        with self.assertRaises(ValueError):
            FullLineSegmenter(processing_mode='unknown')
        with self.new_world_core() as core:
            before = tracking_state(core)
            with self.assertRaises(ValueError):
                core.process(frame(), 0, 0., processing_mode='unknown', **world_arguments())
            self.assertEqual(tracking_state(core), before)


if __name__ == '__main__':
    unittest.main()
