"""Fixture correctness/lifecycle tests; these are not latency benchmarks."""
from copy import deepcopy
from concurrent.futures.process import BrokenProcessPool
import multiprocessing as mp
from threading import Barrier, Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.benchmarks.benchmark_realtime import compare_results
from tests.integration.test_full_line import (CHILDREN, H, PARENTS, frame, priors,
                                              frozen_segmenter, world_arguments)
from white_line.full_line import FullLineSegmenter
from white_line.independent_process import IndependentProcessPool, _ChildLease, _pack_output, _unpack_output
from white_line.observations import LineGeometry
from white_line.parallel_observation import ParentProcessPool
from white_line.parallel_observation import borrowed_input_scope, current_borrowed_inputs


def _controlled_cleanup_child(ready, stop):
    ready.set()
    stop.wait(30.)


class IndependentProcessTests(unittest.TestCase):
    def options(self, **extra):
        result = dict(estimate_motion=False, observer_options={'backend': 'python'})
        result.update(extra)
        return result

    def assert_exact(self, expected, actual):
        result = compare_results(expected, actual)
        self.assertTrue(result['bitwise_exact'], result)
        self.assertTrue(result['numeric_exact'], result)
        self.assertEqual(actual.diagnostics['processing_mode'], 'independent')
        self.assertFalse(actual.diagnostics['history_used'])

    def reference(self, image, fid=0, pts=0., **kwargs):
        with FullLineSegmenter(processing_mode='independent', **self.options()) as core:
            return core.process_projected(image, fid, pts, **kwargs)

    def test_match_templates_reach_spawned_lane_and_per_call_override(self):
        parents, children = PARENTS.copy(), CHILDREN.copy()
        options = self.options(processing_mode='independent',
            parent_segments_world=parents, segments_world=children)
        with FullLineSegmenter(**options) as direct, \
                FullLineSegmenter(independent_workers=1, **options) as lanes:
            # Both configured cores must own their defaults, including the
            # yet-to-spawn lane's constructor options.
            parents[:] += 100.
            children[:] -= 100.
            direct.freeze_widths(.12)
            lanes.freeze_widths(.12)
            startup = lanes.start_observers()
            self.assertEqual(len(startup['workers']), 1)
            narrower = CHILDREN.copy()
            narrower[:, :, 1] = [-.75, .75]
            longer = PARENTS.copy()
            longer[:, :, 1] = [-5., 5.]
            for index, override in enumerate(({}, {'segments_world': narrower},
                    {'parent_segments_world': longer}, {})):
                with self.subTest(override=list(override)):
                    expected = direct.process(frame(), index, index * 33., world_to_image=H, **override)
                    actual = lanes.process(frame(), index, index * 33., world_to_image=H, **override)
                    self.assert_exact(expected, actual)
                    self.assertEqual(sum(r.protection_alpha is not None for r in actual.regions), 3)
                    self.assertGreater(actual.diagnostics['independent_process']['pid'], 0)

    def wait_for(self, predicate):
        from time import monotonic
        deadline = monotonic()+10.
        while not predicate():
            if monotonic() >= deadline:
                self.fail('Readiness predicate timed out')
            Event().wait(.001)

    def test_startup_is_explicit_no_image_and_preserves_parent_opencv(self):
        flags = cv2.getNumThreads(), cv2.useOptimized()
        with IndependentProcessPool(2, self.options()) as pool:
            startup = pool.start()
            self.assertTrue(startup['started'])
            self.assertEqual(len(startup['workers']), 2)
            self.assertEqual(len(set(info['pid'] for info in startup['workers'])), 2)
            self.assertTrue(all(info['opencv_threads'] == 1 for info in startup['workers']))
            for info in startup['workers']:
                self.assert_numeric_startup(info)
            self.assertEqual(pool.snapshot()['submitted'], 0)
        self.assertEqual((cv2.getNumThreads(), cv2.useOptimized()), flags)
        pool.close()
        self.assertTrue(pool.snapshot()['closed'])

    def assert_numeric_startup(self, info):
        self.assertGreaterEqual(info['numeric_warmup_ms'], 0.)
        self.assertEqual(info['numeric_warmup_source'], 'fixed_non_image_constants')
        self.assertFalse(info['image_warmup'])
        self.assertEqual(info['numeric_warmup_operations'], [dict(name='numpy.linalg.svd',
            input_shape=[8, 2], dtype='float64', full_matrices=False, calls=1),
            dict(name='numpy.linalg.det', input_shape=[2, 2], dtype='float64', calls=1),
            dict(name='numpy.linalg.inv', input_shape=[2, 2], dtype='float64', calls=1),
            dict(name='numpy.unique', input_shape=[3], dtype='int64', calls=1)])

    def test_default_none_observer_options_is_a_valid_worker_configuration(self):
        with IndependentProcessPool(1, {'observer_options': None}) as pool:
            actual = pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
            with FullLineSegmenter(processing_mode='independent') as direct:
                expected = direct.process_projected(frame(), 0, 0., priors=priors())
            self.assert_exact(expected, actual)

    def test_projected_results_and_all_arrays_match_direct_core(self):
        image = frame()
        arguments = dict(priors=priors(), parent_priors=priors(y0=30., y1=210.))
        expected = self.reference(image, 7, 0., **arguments)
        with IndependentProcessPool(1, self.options()) as pool:
            for fid, pts in ((7, 0.), (2, 90.), (7, 0.)):
                actual = pool.process('process_projected', image, fid, pts, arguments)
                self.assert_exact(expected, actual)
                detail = actual.diagnostics['independent_process']
                self.assertGreaterEqual(detail['pool_total_ms'], detail['worker_core_ms'])
                self.assertGreaterEqual(detail['lane_wait_ms'], 0.)
                self.assertGreaterEqual(detail['return_delay_ms'], 0.)
                self.assertEqual(actual.frame_id, fid)
                self.assertEqual(actual.timestamp_ms, pts)
            self.assertTrue(actual.diagnostics['independent_process']['mapping_reused'])
            self.assertEqual(pool.snapshot()['completed'], 3)

    def test_started_frame_hotpath_does_not_copy_startup_metadata(self):
        with IndependentProcessPool(1, self.options()) as pool:
            with patch.object(pool, '_start_locked', side_effect=AssertionError('startup copied on hotpath')):
                result = pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
            self.assert_exact(self.reference(frame(), priors=priors()), result)

    def test_fifth_caller_records_capacity_wait_separately_from_lock_and_entry(self):
        with IndependentProcessPool(4, self.options()) as pool:
            occupied, release, waiting = Barrier(5), Event(), Event()
            results, errors = [None]*5, []
            copy_inputs, condition_wait = pool._copy_inputs, pool._condition.wait
            def held_copy(lane, image, mask):
                # The first four callers hold all lanes; the fifth is released
                # only after it has actually entered Condition.wait.
                if not release.is_set():
                    occupied.wait(10.)
                    if not release.wait(10.):
                        raise RuntimeError('test capacity release timed out')
                return copy_inputs(lane, image, mask)
            def observed_wait(*args, **kwargs):
                waiting.set()
                return condition_wait(*args, **kwargs)
            def call(index):
                try:
                    results[index] = pool.process('process_projected', frame(), index, 0., dict(priors=priors()))
                except BaseException as error:
                    errors.append(error)
            with patch.object(pool, '_copy_inputs', side_effect=held_copy), \
                 patch.object(pool._condition, 'wait', side_effect=observed_wait):
                callers = [Thread(target=call, args=(index,)) for index in range(4)]
                for caller in callers:
                    caller.start()
                occupied.wait(10.)
                fifth = Thread(target=call, args=(4,))
                fifth.start()
                self.assertTrue(waiting.wait(10.))
                release.set()
                for caller in [*callers, fifth]:
                    caller.join(10.)
                    self.assertFalse(caller.is_alive())
            self.assertEqual(errors, [])
            for index, result in enumerate(results):
                detail = result.diagnostics['independent_process']
                for name in ('lane_wait_ms', 'lane_lock_wait_ms', 'lane_capacity_wait_ms', 'lane_entry_ms'):
                    self.assertGreaterEqual(detail[name], 0.)
                self.assertEqual(detail['lane_capacity_wait_count'] == 0, index < 4)

    def test_world_profile_and_child_arrays_are_preserved(self):
        with frozen_segmenter(observer_options={'backend': 'python'}) as direct:
            profile = deepcopy(direct.width_profile)
            expected = direct.process(frame(), 3, 0., processing_mode='independent', **world_arguments())
        with IndependentProcessPool(1, self.options(width_profile=profile)) as pool:
            actual = pool.process('process', frame(), 3, 0., world_arguments())
            self.assert_exact(expected, actual)
            self.assertEqual(actual.diagnostics['width_profile'], profile)

    def test_prepare_preallocates_all_lanes_and_inner_observers_without_frames(self):
        shape = frame().shape
        with IndependentProcessPool(2, self.options(observer_workers=2, observer_execution='process')) as pool:
            preparation = pool.prepare(shape, occlusion_dtype=np.uint8)
            self.assertTrue(preparation['no_images'])
            self.assertEqual(preparation['frame_observations'], 0)
            self.assertEqual(preparation['frame_shape'], list(shape))
            output_capacity = 6*shape[0]*shape[1]*4
            self.assertEqual(preparation['shared_buffer_bytes'],
                             2*(frame().nbytes + np.prod(shape[:2]) + output_capacity))
            self.assertEqual(preparation['output_buffer_capacity_bytes'], 2*output_capacity)
            self.assertEqual(pool.snapshot()['submitted'], 0)
            self.assertEqual(pool.snapshot()['completed'], 0)
            before_names = [[buffer.memory.name for buffer in lane.buffers.values()] for lane in pool._lanes]
            for info in preparation['workers']:
                self.assertEqual(info['cached_mappings'], 3)
                self.assertGreater(info['touched_pages'], 0)
                self.assertEqual(info['touched_bytes'], info['touched_pages'])
                self.assertEqual(info['mapped_bytes'], frame().nbytes + np.prod(shape[:2]) + output_capacity)
                inner = info['inner_preparation']
                self.assertTrue(inner['no_images'])
                self.assertEqual(inner['frame_observations'], 0)
                self.assertEqual(inner['owned_input_bytes'], 0)
                self.assertEqual(inner['shared_buffer_bytes'], 0)
                self.assertEqual(inner['borrowed_input_bytes'], frame().nbytes + np.prod(shape[:2]))
                self.assertEqual(len(inner['workers']), 2)
                self.assertTrue(all(worker['cached_mappings'] == 2 for worker in inner['workers']))
                self.assertTrue(all(worker['touched_pages'] > 0 for worker in inner['workers']))
            arguments = dict(priors=priors(), occlusion_mask=np.zeros(shape[:2], np.uint8))
            actual = pool.process('process_projected', frame(), 0, 0., arguments)
            self.assert_exact(self.reference(frame(), **arguments), actual)
            self.assertTrue(actual.diagnostics['independent_process']['mapping_reused'])
            self.assertEqual(before_names,
                             [[buffer.memory.name for buffer in lane.buffers.values()] for lane in pool._lanes])

    def test_prepare_shape_and_mask_replacement_is_safe_and_reusable(self):
        with IndependentProcessPool(1, self.options()) as pool:
            pool.prepare(frame().shape, occlusion_dtype=np.float32)
            for shape, dtype in (((248, 328, 3), None), (frame().shape, bool)):
                preparation = pool.prepare(shape, occlusion_dtype=dtype)
                self.assertEqual(preparation['frame_shape'], list(shape))
                self.assertEqual(preparation['workers'][0]['cached_mappings'], 2 if dtype is None else 3)
                self.assertEqual(preparation['output_buffer_capacity_bytes'], 6*shape[0]*shape[1]*4)
                image = np.zeros(shape, np.uint8)
                image[:frame().shape[0], :frame().shape[1]] = frame()
                mask = None if dtype is None else np.zeros(shape[:2], dtype)
                arguments = dict(priors=priors(), occlusion_mask=mask)
                actual = pool.process('process_projected', image, 0, 0., arguments)
                self.assert_exact(self.reference(image, **arguments), actual)

    def test_prepare_metadata_is_validated_before_allocating(self):
        with IndependentProcessPool(1, self.options()) as pool:
            for shape, dtype in (((240., 320, 3), None), ((True, 320, 3), None),
                                 ((240, 320, 4), None), ((1, 320, 3), None),
                                 ((240, 320, 3), complex), ((240, 320, 3), object),
                                 ((2**63, 320, 3), None)):
                with self.subTest(shape=shape, dtype=dtype), self.assertRaises(ValueError):
                    pool.prepare(shape, occlusion_dtype=dtype)
            self.assertEqual(pool.snapshot()['submitted'], 0)
            self.assertTrue(all(not lane.buffers for lane in pool._lanes))

    def test_two_parent_workers_route_center_and_right_to_distinct_pids(self):
        geometry = LineGeometry([160., 30.], [160., 210.], 4., 4.)
        with ParentProcessPool(2, backend='python') as pool:
            prepared = pool.prepare(frame().shape, occlusion_dtype=np.uint8)
            self.assertTrue(prepared['no_images'])
            self.assertEqual(prepared['frame_observations'], 0)
            self.assertEqual(len(prepared['workers']), 2)
            observed = pool.observe(frame(), [geometry, None, geometry],
                np.zeros(frame().shape[:2], np.uint8), {'backend': 'python'})
            self.assertIsNone(observed[1])
            self.assertIsNotNone(observed[0].geometry)
            self.assertIsNotNone(observed[2].geometry)
            records = pool.diagnostics['workers']
            self.assertEqual([record['parent_index'] for record in records], [0, 2])
            self.assertEqual([record['worker_index'] for record in records], [0, 1])
            self.assertEqual(len(set(record['pid'] for record in records)), 2)
            self.assertTrue(all(record['mapping_reused'] for record in records))

    def test_borrowed_scope_is_call_local_and_resets_after_exceptions(self):
        image, other = frame(), frame()
        descriptor = ('test-frame', image.shape, image.dtype.str)
        self.assertIsNone(current_borrowed_inputs(image))
        with self.assertRaisesRegex(RuntimeError, 'controlled scope'):
            with borrowed_input_scope(image, None, descriptor, None):
                self.assertEqual(current_borrowed_inputs(image), (descriptor, None))
                self.assertIsNone(current_borrowed_inputs(other))
                observed = []
                thread = Thread(target=lambda: observed.append(current_borrowed_inputs(image)))
                thread.start()
                thread.join(5.)
                self.assertEqual(observed, [None])
                with borrowed_input_scope(other, None, descriptor, None):
                    self.assertIsNone(current_borrowed_inputs(image))
                self.assertEqual(current_borrowed_inputs(image), (descriptor, None))
                raise RuntimeError('controlled scope')
        self.assertIsNone(current_borrowed_inputs(image))

    def test_parent_borrowed_observation_matches_owned_and_flushes_before_release(self):
        from multiprocessing import shared_memory
        image, mask = frame(), np.zeros(frame().shape[:2], np.uint8)
        image_memory = shared_memory.SharedMemory(create=True, size=image.nbytes)
        mask_memory = shared_memory.SharedMemory(create=True, size=mask.nbytes)
        shared_image = np.ndarray(image.shape, image.dtype, buffer=image_memory.buf)
        shared_mask = np.ndarray(mask.shape, mask.dtype, buffer=mask_memory.buf)
        np.copyto(shared_image, image)
        np.copyto(shared_mask, mask)
        descriptors = ((image_memory.name, image.shape, image.dtype.str),
                       (mask_memory.name, mask.shape, mask.dtype.str))
        geometry = LineGeometry([160., 30.], [160., 210.], 4., 4.)
        try:
            with ParentProcessPool(2, backend='python') as pool:
                expected = pool.observe(image, [geometry, None, geometry], mask)
                prepared = pool.prepare_borrowed(image.shape, *descriptors)
                self.assertEqual(prepared['owned_input_bytes'], 0)
                self.assertEqual(prepared['borrowed_input_bytes'], image.nbytes+mask.nbytes)
                actual = pool.observe_borrowed(shared_image, [geometry, None, geometry], shared_mask,
                                              descriptors=descriptors)
                for original, borrowed in zip(expected, actual):
                    if original is None:
                        self.assertIsNone(borrowed)
                    else:
                        self.assertEqual(original.geometry.to_dict(), borrowed.geometry.to_dict())
                        self.assertEqual(original.samples.tobytes(), borrowed.samples.tobytes())
                        self.assertEqual(original.weights.tobytes(), borrowed.weights.tobytes())
                        self.assertEqual(original.width_samples, borrowed.width_samples)
                        self.assertEqual(original.confidence, borrowed.confidence)
                self.assertEqual(pool.diagnostics['input_copy_bytes'], 0)
                self.assertEqual(pool.diagnostics['copy_ms'], 0.)
                self.assertEqual(pool.diagnostics['owned_input_bytes'], 0)
                self.assertTrue(all(worker['mapping_reused'] for worker in pool.diagnostics['workers']))
                self.assertTrue(pool.flush_borrowed_inputs()['released'])
                self.assertIsNone(pool._borrowed_descriptors)
                # Normal owned input remains usable after leaving borrowed mode.
                pool.observe(image, [geometry, None, geometry], mask)
                self.assertEqual(pool.diagnostics['borrowed_input_bytes'], 0)
                self.assertGreater(pool.diagnostics['owned_input_bytes'], 0)
        finally:
            shared_image = shared_mask = None
            image_memory.close()
            image_memory.unlink()
            mask_memory.close()
            mask_memory.unlink()

    def test_borrowed_nested_readers_release_before_outer_resize_and_close(self):
        arguments = dict(priors={**priors(), 'right_penalty_front': priors()['center_midline']})
        with IndependentProcessPool(1, self.options(observer_workers=2, observer_execution='process')) as pool:
            for shape in (frame().shape, (248, 328, 3), frame().shape):
                pool.prepare(shape)
                image = np.zeros(shape, np.uint8)
                image[:frame().shape[0], :frame().shape[1]] = frame()
                result = pool.process('process_projected', image, 0, 0., arguments)
                self.assert_exact(self.reference(image, **arguments), result)
                detail = result.diagnostics['process_observers']
                self.assertEqual(detail['owned_input_bytes'], 0)
                self.assertEqual(detail['input_copy_bytes'], 0)
                self.assertEqual(detail['copy_ms'], 0.)
                self.assertEqual(detail['borrowed_input_bytes'], image.nbytes)
        self.assertFalse(any(child.name.startswith('white-line-frame-') for child in mp.active_children()))

    def test_concurrent_callers_receive_own_frames_without_source_order_wait(self):
        images = [np.roll(frame(), dx, axis=1) for dx in (0, 2, -2, 4)]
        arguments = [dict(priors=priors(x=x), scene_id=f'caller-{i}')
                     for i, x in enumerate((160., 162., 158., 164.))]
        expected = [self.reference(image, 5, 0., **arg) for image, arg in zip(images, arguments)]
        with IndependentProcessPool(2, self.options()) as pool:
            start, values, errors = Barrier(5), [None]*4, []
            def call(index):
                try:
                    start.wait(timeout=10.)
                    values[index] = pool.process('process_projected', images[index], 5, 0., arguments[index])
                except BaseException as error:
                    errors.append(error)
            threads = [Thread(target=call, args=(i,)) for i in range(4)]
            for thread in threads:
                thread.start()
            start.wait(timeout=10.)
            for thread in threads:
                thread.join(10.)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            for original, actual in zip(expected, values):
                self.assert_exact(original, actual)
                self.assertEqual(original.scene_id, actual.scene_id)
            self.assertEqual(pool.snapshot()['active_calls'], 0)

    def test_shape_mask_dtype_and_mask_removal_release_cached_mappings(self):
        with IndependentProcessPool(1, self.options()) as pool:
            for image, mask in ((frame(), np.zeros(frame().shape[:2], np.uint8)),
                                (np.pad(frame(), ((0, 8), (0, 8), (0, 0))), None),
                                (frame(), np.zeros(frame().shape[:2], np.float32)),
                                (frame(), np.zeros(frame().shape[:2], bool))):
                arguments = dict(priors=priors(), occlusion_mask=mask)
                expected = self.reference(image, **arguments)
                actual = pool.process('process_projected', image, 0, 0., arguments)
                self.assert_exact(expected, actual)
                self.assertEqual(actual.diagnostics['independent_process']['cached_mappings'],
                                 2 if mask is None else 3)

    def test_shared_output_restores_owned_arrays_and_no_previous_result_aliases(self):
        arguments = dict(priors=priors())
        expected = self.reference(frame(), **arguments)
        with IndependentProcessPool(1, self.options()) as pool:
            pool.prepare(frame().shape)
            first = pool.process('process_projected', frame(), 0, 0., arguments)
            self.assert_exact(expected, first)
            region = first.regions[0]
            self.assertTrue(region.protection_alpha.flags.owndata)
            self.assertTrue(region.raw_protection_alpha.flags.owndata)
            region.protection_alpha.fill(.123)
            region.raw_protection_alpha.fill(.456)
            second = pool.process('process_projected', frame(), 0, 0., arguments)
            self.assert_exact(expected, second)
            self.assertTrue(np.all(region.protection_alpha == np.float32(.123)))
            self.assertTrue(np.all(region.raw_protection_alpha == np.float32(.456)))
            detail = second.diagnostics['independent_process']
            self.assertEqual(detail['output_bytes'], sum(array.nbytes for item in second.regions
                for array in (item.protection_alpha, item.raw_protection_alpha) if array is not None))
            self.assertGreaterEqual(detail['worker_output_copy_ms'], 0.)
            self.assertGreaterEqual(detail['caller_output_copy_ms'], 0.)
            self.assertEqual(detail['output_buffer_capacity_bytes'], 6*frame().shape[0]*frame().shape[1]*4)
        # Returned arrays remain valid after every shared buffer is closed.
        self.assert_exact(expected, second)

    def test_shared_output_capacity_and_descriptor_bounds_are_checked(self):
        alpha = np.ones((3, 4), np.float32)
        result = SimpleNamespace(regions=[SimpleNamespace(protection_alpha=alpha,
            raw_protection_alpha=alpha.copy())])
        with self.assertRaisesRegex(ValueError, 'capacity'):
            _pack_output(result, np.empty(alpha.nbytes, np.uint8))
        self.assertIs(result.regions[0].protection_alpha, alpha)
        output = np.empty(2*alpha.nbytes, np.uint8)
        descriptions, byte_count = _pack_output(result, output)
        self.assertEqual(byte_count, 2*alpha.nbytes)
        invalid = deepcopy(descriptions)
        invalid[0]['shape'] = (100, 100)
        with self.assertRaises(BrokenProcessPool):
            _unpack_output(result, output, invalid)
        self.assertEqual(_unpack_output(result, output, descriptions), byte_count)
        np.testing.assert_array_equal(result.regions[0].protection_alpha, alpha)

    def test_business_validation_error_leaves_worker_reusable(self):
        with IndependentProcessPool(1, self.options()) as pool:
            with self.assertRaises(ValueError):
                pool.process('process_projected', frame(), 0, 0., dict(priors=priors(), motion_h=np.zeros((3, 3))))
            self.assertIsNone(pool.snapshot()['broken'])
            actual = pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
            self.assert_exact(self.reference(frame(), priors=priors()), actual)

    def test_dead_worker_poison_is_explicit_and_close_releases_buffers(self):
        pool = IndependentProcessPool(1, self.options())
        pool.start()
        pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
        lane = pool._lanes[0]
        names = [buffer.memory.name for buffer in lane.buffers.values()]
        lane.process.terminate()
        lane.process.join(5.)
        with self.assertRaises(BrokenProcessPool):
            pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
        self.assertIsNotNone(pool.snapshot()['broken'])
        with self.assertRaises(BrokenProcessPool):
            pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
        pool.close()
        from multiprocessing import shared_memory
        for name in names:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name, create=False)

    def test_reply_timeout_poisons_without_releasing_an_active_read_early(self):
        pool = IndependentProcessPool(1, self.options())
        pool.start()
        with patch.object(pool, '_receive', side_effect=BrokenProcessPool('controlled timeout')):
            with self.assertRaisesRegex(BrokenProcessPool, 'controlled timeout'):
                pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
        self.assertEqual(pool.snapshot()['active_calls'], 0)
        self.assertTrue(pool._lanes[0].buffers)
        pool.close()
        self.assertTrue(pool.snapshot()['closed'])

    def owned_cleanup_fixture(self):
        context = mp.get_context('spawn')
        ready, stop = context.Event(), context.Event()
        child = context.Process(target=_controlled_cleanup_child, args=(ready, stop),
                                name='white-line-cleanup-fixture')
        child.start()
        self.assertTrue(ready.wait(10.))
        pool = IndependentProcessPool(1, self.options())
        pool.start()
        pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
        lease = _ChildLease(child.pid)
        pool._lanes[0].child_leases.append(lease)
        pool._broken = 'controlled forced-cleanup fixture'
        return pool, child, stop, lease

    def cleanup_owned_fixture(self, pool, child, stop):
        # A forcibly terminated multiprocessing.Condition waiter cannot ACK a
        # later Event.set; terminate/join directly rather than notifying it.
        if child.is_alive():
            child.terminate()
        child.join(10.)
        pool.close()
        child.close()

    def test_forced_close_confirms_owned_nested_process_exit(self):
        pool, child, stop, lease = self.owned_cleanup_fixture()
        try:
            with patch.object(lease, 'wait', wraps=lease.wait) as confirmed:
                pool.close()
            confirmed.assert_called_once()
            child.join(10.)
            self.assertFalse(child.is_alive())
            self.assertTrue(pool.snapshot()['closed'])
        finally:
            self.cleanup_owned_fixture(pool, child, stop)

    def test_forced_close_timeout_preserves_buffers_and_leases_for_retry(self):
        from multiprocessing import shared_memory
        pool, child, stop, lease = self.owned_cleanup_fixture()
        try:
            lane = pool._lanes[0]
            names = [buffer.memory.name for buffer in lane.buffers.values()]
            with patch.object(lease, 'wait', return_value=False):
                with self.assertRaisesRegex(TimeoutError, 'nested observer did not exit'):
                    pool.close()
            self.assertFalse(pool.snapshot()['closed'])
            self.assertTrue(lane.buffers)
            self.assertIn(lane, pool._lanes)
            self.assertIn(lease, lane.child_leases)
            for name in names:
                retained = shared_memory.SharedMemory(name=name, create=False)
                retained.close()
            pool.close()
            self.assertTrue(pool.snapshot()['closed'])
            child.join(10.)
            self.assertFalse(child.is_alive())
            for name in names:
                with self.assertRaises(FileNotFoundError):
                    shared_memory.SharedMemory(name=name, create=False)
        finally:
            self.cleanup_owned_fixture(pool, child, stop)

    def test_base_exception_in_flight_poisons_instead_of_reusing_shared_input(self):
        pool = IndependentProcessPool(1, self.options())
        pool.start()
        with patch.object(pool, '_receive', side_effect=KeyboardInterrupt('controlled interrupt')):
            with self.assertRaisesRegex(KeyboardInterrupt, 'controlled interrupt'):
                pool.process('process_projected', frame(), 0, 0., dict(priors=priors()))
        self.assertEqual(pool.snapshot()['active_calls'], 0)
        self.assertIsNotNone(pool.snapshot()['broken'])
        self.assertEqual(pool.snapshot()['available_lanes'], [])
        self.assertTrue(pool._lanes[0].buffers)
        self.assertTrue(pool._lanes[0].in_flight)
        with self.assertRaises(BrokenProcessPool):
            pool.process('process_projected', frame(), 1, 33., dict(priors=priors()))
        pool.close()

    def test_close_waits_active_reader_and_rejects_waiting_caller(self):
        pool = IndependentProcessPool(1, self.options())
        pool.start()
        entered, release = Event(), Event()
        values, errors = [], []
        original = pool._copy_inputs
        def held(*args):
            entered.set()
            if not release.wait(10.):
                raise RuntimeError('test release timed out')
            return original(*args)
        def call():
            try:
                values.append(pool.process('process_projected', frame(), 0, 0., dict(priors=priors())))
            except BaseException as error:
                errors.append(error)
        with patch.object(pool, '_copy_inputs', side_effect=held):
            active = Thread(target=call)
            active.start()
            self.assertTrue(entered.wait(10.))
            with self.assertRaisesRegex(RuntimeError, 'active calls'):
                pool.prepare(frame().shape)
            waiting = Thread(target=call)
            waiting.start()
            closer = Thread(target=pool.close)
            closer.start()
            self.wait_for(lambda: pool.snapshot()['closing'])
            self.assertTrue(closer.is_alive())
            release.set()
            for thread in (active, waiting, closer):
                thread.join(10.)
                self.assertFalse(thread.is_alive())
        self.assertEqual(len(values), 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], RuntimeError)
        self.assertTrue(pool.snapshot()['closed'])

    def test_nested_parent_observers_start_and_stop_with_frame_worker(self):
        with IndependentProcessPool(1, self.options(observer_workers=3, observer_execution='process')) as pool:
            children = pool.startup_info['workers'][0]['observers']['workers']
            self.assertEqual(len(children), 3)
            self.assertEqual(len(set(info['pid'] for info in children)), 3)
            self.assert_numeric_startup(pool.startup_info['workers'][0])
            for info in children:
                self.assert_numeric_startup(info)
            arguments = dict(priors=priors())
            actual = pool.process('process_projected', frame(), 0, 0., arguments)
            self.assert_exact(self.reference(frame(), **arguments), actual)
        self.assertFalse(any(child.name.startswith('white-line-frame-') for child in mp.active_children()))

    def test_invalid_pool_and_input_fail_explicitly(self):
        for workers in (True, 0, 33, 1.5):
            with self.assertRaises(ValueError):
                IndependentProcessPool(workers, {})
        pool = IndependentProcessPool(1, self.options())
        for method, image, kwargs in (('unknown', frame(), {}),
                                     ('process', frame().astype(float), {}),
                                     ('process', frame(), {'processing_mode': 'ordered'})):
            with self.assertRaises(ValueError):
                pool.process(method, image, 0, 0., kwargs)
        pool.close()
        with self.assertRaises(RuntimeError):
            pool.start()


if __name__ == '__main__':
    unittest.main()
