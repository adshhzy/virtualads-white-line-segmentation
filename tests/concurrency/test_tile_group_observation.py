"""All-tile grouping and minimal diagnostics preserve the frozen serial fit."""
from concurrent.futures.process import BrokenProcessPool
import hashlib
import inspect
import json
from multiprocessing import shared_memory
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.fixtures import block_observer_015aa60 as frozen
from tests.detection.test_block_lsd import horizontal_scene
from white_line import _native_lsd as native
from white_line.block_lsd import (observe_full_line, prepare_full_line,
                                  run_tile_group, merge_full_line)
from white_line.observations import LineGeometry
from white_line.parallel_observation import ParentProcessPool
from white_line.parallel_observation import _schedule_tile_groups, _complete_parent_plans


class TileGroupObservationTests(unittest.TestCase):
    def test_frozen_oracle_body_matches_recorded_source_hash_without_git(self):
        body = inspect.getsource(frozen.observe_full_line).replace(
            'from white_line import _native_lsd', 'from . import _native_lsd')
        self.assertEqual(hashlib.sha256(body.rstrip('\r\n').encode()).hexdigest(),
                         frozen.SOURCE_FUNCTION_SHA256)
    def scene(self):
        image, _, _ = horizontal_scene(offset=-3., slope=6., shape=(180, 640))
        prior = LineGeometry([-50., 86.3], [690., 94.7], 6., 8.)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[65:115, 230:280] = 255
        return image, prior, mask

    def assert_exact(self, expected, actual, *, compare_tiles=True):
        if expected.geometry is None:
            self.assertIsNone(actual.geometry)
        else:
            self.assertIsNotNone(actual.geometry, actual.diagnostics)
            self.assertEqual(expected.geometry.p0.tobytes(), actual.geometry.p0.tobytes())
            self.assertEqual(expected.geometry.p1.tobytes(), actual.geometry.p1.tobytes())
            self.assertEqual(expected.geometry.width0, actual.geometry.width0)
            self.assertEqual(expected.geometry.width1, actual.geometry.width1)
        for name in ('confidence', 'support', 'residual_px', 'width_samples'):
            self.assertEqual(getattr(expected, name), getattr(actual, name), name)
        for name in ('samples', 'weights'):
            before, after = getattr(expected, name), getattr(actual, name)
            self.assertEqual(before.dtype, after.dtype)
            self.assertEqual(before.shape, after.shape)
            self.assertEqual(before.tobytes(), after.tobytes(), name)
        ignored = {'timings_ms', 'diagnostics_level', 'block_count', 'pixel_count',
                   'lsd_calls', 'shared_preparation'}
        if not compare_tiles:
            ignored.add('tiles')
        self.assertEqual({key: value for key, value in expected.diagnostics.items() if key not in ignored},
                         {key: value for key, value in actual.diagnostics.items() if key not in ignored})

    def test_serial_shared_stages_match_frozen_python_and_native(self):
        image, prior, mask = self.scene()
        backends = ['python'] + (['native'] if native.backend_status()['available'] else [])
        for backend in backends:
            for widths in (False, True):
                with self.subTest(backend=backend, widths=widths):
                    options = dict(backend=backend, occlusion_mask=mask, collect_width_samples=widths)
                    expected = frozen.observe_full_line(image, prior, **options)
                    actual = observe_full_line(image, prior, **options)
                    self.assert_exact(expected, actual)

    def test_plan_pickle_preserves_numpy_scalar_and_map_dtypes_and_merge_order(self):
        image, prior, mask = self.scene()
        plan, context = prepare_full_line(image, prior, backend='python', occlusion_mask=mask)
        copied = pickle.loads(pickle.dumps(plan))
        for name in ('lower', 'upper', 'length'):
            self.assertIs(type(getattr(copied, name)), np.float64)
        self.assertEqual(copied.starts.dtype, np.float64)
        self.assertIs(type(copied.starts[0]), np.float64)
        self.assertIs(type(copied.tile_span), float)
        self.assertTrue(all(values.dtype == np.float32 for values in copied.along_values))
        for before, after in zip(plan.along_values, copied.along_values):
            self.assertEqual(before.tobytes(), after.tobytes())
        groups = [run_tile_group(copied, context, range(start, min(start+2, len(copied.starts))))
                  for start in range(0, len(copied.starts), 2)]
        actual = merge_full_line(copied, list(reversed(groups)))
        self.assert_exact(frozen.observe_full_line(image, prior, backend='python', occlusion_mask=mask), actual)
        with self.assertRaisesRegex(ValueError, 'partition'):
            merge_full_line(copied, groups+groups[:1])
        with self.assertRaisesRegex(ValueError, 'partition'):
            merge_full_line(copied, groups[:-1])

    def test_minimal_keeps_complete_counters_and_timers_without_tile_dicts(self):
        image, prior, mask = self.scene()
        for backend in ['python'] + (['native'] if native.backend_status()['available'] else []):
            options = dict(backend=backend, occlusion_mask=mask, collect_width_samples=False)
            full = observe_full_line(image, prior, **options)
            minimal = observe_full_line(image, prior, diagnostics_level='minimal', **options)
            self.assert_exact(full, minimal, compare_tiles=False)
            self.assertNotIn('tiles', minimal.diagnostics)
            self.assertEqual(minimal.diagnostics['block_count'], len(full.diagnostics['tiles']))
            self.assertEqual(minimal.diagnostics['pixel_count'],
                             sum(np.prod(tile['tile_shape']) for tile in full.diagnostics['tiles']))
            self.assertEqual(minimal.diagnostics['lsd_calls'],
                             sum(tile['lsd_called'] for tile in full.diagnostics['tiles']))
            self.assertEqual(set(full.diagnostics['timings_ms']), set(minimal.diagnostics['timings_ms']))
            json.dumps(minimal.diagnostics, allow_nan=False)

    def test_no_observation_early_paths_and_minimal_validation(self):
        image, prior, _ = self.scene()
        cases = [(prior, np.ones(image.shape[:2], np.uint8)),
                 (LineGeometry([20., 1000.], [380., 1000.], 4., 4.), None)]
        for backend in ['python'] + (['native'] if native.backend_status()['available'] else []):
            for current, mask in cases:
                expected = frozen.observe_full_line(image, current, backend=backend, occlusion_mask=mask)
                actual = observe_full_line(image, current, backend=backend, occlusion_mask=mask,
                                           diagnostics_level='minimal')
                self.assert_exact(expected, actual, compare_tiles=False)
                self.assertNotIn('tiles', actual.diagnostics)
                self.assertEqual(actual.diagnostics['lsd_calls'], 0)
        with self.assertRaisesRegex(ValueError, 'diagnostics_level'):
            observe_full_line(image, prior, diagnostics_level='unknown')

    def test_mixed_native_capacity_fallback_still_matches_frozen_serial(self):
        if not native.backend_status()['available']:
            self.skipTest('Native backend unavailable')
        image, prior, mask = self.scene()
        original = native._sample_tile_impl
        def mixed(*args, **kwargs):
            return None if kwargs['tile_id'] % 2 else original(*args, **kwargs)
        with patch.object(native, '_sample_tile_impl', side_effect=mixed):
            for widths in (False, True):
                options = dict(backend='native', occlusion_mask=mask, collect_width_samples=widths)
                expected = frozen.observe_full_line(image, prior, **options)
                actual = observe_full_line(image, prior, **options)
                self.assertGreater(actual.diagnostics['native_fallback_tiles'], 0)
                self.assert_exact(expected, actual)
                for level in ('full', 'minimal'):
                    plan, context = prepare_full_line(image, prior, diagnostics_level=level, **options)
                    for size in (1, 2, 4):
                        groups = [run_tile_group(plan, context, range(start, min(start+size, len(plan.starts))))
                                  for start in range(0, len(plan.starts), size)]
                        merged = merge_full_line(plan, list(reversed(groups)))
                        self.assert_exact(expected, merged, compare_tiles=level == 'full')

    def test_single_and_two_parent_groups_use_all_workers_and_restore_identity(self):
        image, prior, mask = self.scene()
        backends = ['python'] + (['native'] if native.backend_status()['available'] else [])
        for backend in backends:
            with ParentProcessPool(2, backend=backend) as pool:
                for group_size in (1, 2, 4):
                    for parents in ([prior], [prior, None, prior]):
                        with self.subTest(backend=backend, group_size=group_size, parents=len(parents)):
                            for level in ('full', 'minimal'):
                                for widths in (False, True):
                                    options = dict(backend=backend, collect_width_samples=widths, diagnostics_level=level)
                                    actual = pool.observe_tile_groups(image, parents, mask, options, group_size=group_size)
                                    for supplied, result in zip(parents, actual):
                                        if supplied is None:
                                            self.assertIsNone(result)
                                        else:
                                            expected = frozen.observe_full_line(image, supplied, backend=backend,
                                                occlusion_mask=mask, collect_width_samples=widths)
                                            self.assert_exact(expected, result, compare_tiles=level == 'full')
                                    self.assertEqual(pool.diagnostics['submitted_jobs'], 2)
                                    self.assertEqual(pool.diagnostics['joined_jobs'], 2)
                                    self.assertEqual(len(set(worker['pid'] for worker in pool.diagnostics['workers'])), 2)
                                    self.assertEqual(pool.diagnostics['input_copy_bytes'], image.nbytes+mask.nbytes)
                                    self.assertGreater(pool.diagnostics['result_payload_bytes'], 0)
                                    self.assertGreater(pool.diagnostics['candidate_array_bytes'], 0)
                                    json.dumps(pool.diagnostics, allow_nan=False)

    def test_tile_groups_borrow_existing_inputs_and_resize_after_reader_flush(self):
        image, prior, mask = self.scene()
        image_memory = shared_memory.SharedMemory(create=True, size=image.nbytes)
        mask_memory = shared_memory.SharedMemory(create=True, size=mask.nbytes)
        shared_image = np.ndarray(image.shape, image.dtype, buffer=image_memory.buf)
        shared_mask = np.ndarray(mask.shape, mask.dtype, buffer=mask_memory.buf)
        np.copyto(shared_image, image)
        np.copyto(shared_mask, mask)
        descriptors = ((image_memory.name, image.shape, image.dtype.str),
                       (mask_memory.name, mask.shape, mask.dtype.str))
        try:
            with ParentProcessPool(2, backend='python') as pool:
                actual = pool.observe_tile_groups(shared_image, [prior], shared_mask,
                    {'backend': 'python'}, group_size=2, descriptors=descriptors)[0]
                self.assert_exact(frozen.observe_full_line(image, prior, backend='python', occlusion_mask=mask), actual)
                self.assertEqual(pool.diagnostics['input_copy_bytes'], 0)
                self.assertEqual(pool.diagnostics['owned_input_bytes'], 0)
                self.assertEqual(pool.diagnostics['borrowed_input_bytes'], image.nbytes+mask.nbytes)
                pool.flush_borrowed_inputs()
                pool.prepare((200, 660, 3))
                following = pool.observe_tile_groups(image, [prior], mask, {'backend': 'python'})[0]
                self.assert_exact(actual, following)
        finally:
            shared_image = shared_mask = None
            image_memory.close()
            image_memory.unlink()
            mask_memory.close()
            mask_memory.unlink()

    def test_pending_bundle_failure_poisons_and_drains_all_readers(self):
        image, prior, mask = self.scene()
        pool = ParentProcessPool(2, backend='python')
        pool.start()
        with patch.object(pool, '_receive', side_effect=BrokenProcessPool('controlled bundle failure')):
            with self.assertRaisesRegex(BrokenProcessPool, 'controlled bundle failure'):
                pool.observe_tile_groups(image, [prior], mask, {'backend': 'python'})
        self.assertTrue(pool._broken)
        self.assertEqual(pool._processes, [])
        self.assertEqual(pool._pending_requests, set())
        pool.close()

    def test_naturally_complete_parents_fit_in_workers_with_exact_full_and_compact_results(self):
        image, _, _ = horizontal_scene()
        parents = [LineGeometry([20., 90.], [140., 90.], 6., 6.),
                   LineGeometry([260., 90.], [380., 90.], 6., 6.)]
        for backend in ['python'] + (['native'] if native.backend_status()['available'] else []):
            for compact in (False, True):
                with ParentProcessPool(2, backend=backend, compact_results=compact) as pool:
                    for level in ('full', 'minimal'):
                        options = dict(backend=backend, diagnostics_level=level)
                        expected = pool.observe(image, parents, observer_options=options)
                        actual = pool.observe_tile_groups(image, parents, observer_options=options, group_size=2)
                        for before, after in zip(expected, actual):
                            self.assert_exact(before, after)
                        self.assertEqual(pool.diagnostics['complete_parent_count'], 2)
                        self.assertGreaterEqual(pool.diagnostics['worker_local_fit_ms'], 0.)
                        self.assertEqual(sum(worker['complete_parent_count']
                            for worker in pool.diagnostics['workers']), 2)
                        self.assertTrue(all(worker['returned_candidate_array_bytes'] == 0
                                            for worker in pool.diagnostics['workers']))

    def test_short_parent_coalesce_respects_budget_and_all_tile_identities(self):
        def plan(count):
            return SimpleNamespace(normal_components=np.empty((1, 2)),
                                   along_values=tuple(np.empty(10, np.float32) for _ in range(count)))
        for short_count, long_count, accepted in ((6, 13, True), (3, 5, False)):
            plans = [plan(short_count), plan(long_count)]
            tasks = [(sum(values.size for values in current.along_values[begin:begin+2]),
                      index, current, tuple(range(begin, min(begin+2, len(current.along_values)))))
                     for index, current in enumerate(plans)
                     for begin in range(0, len(current.along_values), 2)]
            with patch('white_line.parallel_observation._COALESCE_SHORT_PARENT', True):
                bundles, info = _schedule_tile_groups(tasks, plans, 2)
            self.assertEqual(info['coalesced_parent_index'] is not None, accepted)
            flattened = [(index, tile) for jobs in bundles for index, _, tiles in jobs for tile in tiles]
            self.assertEqual(sorted(flattened), [(index, tile) for index, current in enumerate(plans)
                                                for tile in range(len(current.along_values))])
            self.assertTrue(all(len(tiles) <= 2 for jobs in bundles for _, _, tiles in jobs))
            if accepted:
                self.assertEqual(sum(0 in _complete_parent_plans(jobs) for jobs in bundles), 1)
                self.assertLessEqual(info['reserved_pixel_makespan'],
                    info['baseline_pixel_makespan']+info['coalesce_allowed_increase_pixels'])

    def test_coalesced_multi_group_parent_matches_frozen_geometry_and_width_evidence(self):
        image, _, _ = horizontal_scene(shape=(180, 708))
        parents = [LineGeometry([20., 90.], [340., 90.], 6., 6.),
                   LineGeometry([-40., 90.], [748., 90.], 6., 6.)]
        options = dict(backend='python', tile_length_px=80, overlap_px=24)
        with patch('white_line.parallel_observation._COALESCE_SHORT_PARENT', True), \
                ParentProcessPool(2, backend='python') as pool:
            actual = pool.observe_tile_groups(image, parents, observer_options=options, group_size=2)
            self.assertEqual(pool.diagnostics['coalesced_parent_index'], 0)
            self.assertEqual(pool.diagnostics['complete_parent_count'], 1)
            for prior, observed in zip(parents, actual):
                self.assert_exact(frozen.observe_full_line(image, prior, **options), observed)

    def test_malformed_local_fit_cannot_silently_replace_a_line_with_none(self):
        image, _, _ = horizontal_scene()
        parents = [LineGeometry([20., 90.], [140., 90.], 6., 6.),
                   LineGeometry([260., 90.], [380., 90.], 6., 6.)]
        with ParentProcessPool(2, backend='python') as pool:
            pool.start()
            receive = pool._receive
            def corrupt(*args, **kwargs):
                kind, payload = receive(*args, **kwargs)
                if kind == 'ok':
                    results, fitted, worker = payload
                    self.assertTrue(fitted)
                    fitted = [(fitted[0][0], None)]
                    return kind, (results, fitted, worker)
                return kind, payload
            with patch.object(pool, '_receive', side_effect=corrupt):
                with self.assertRaisesRegex(BrokenProcessPool, 'worker-local parent fit'):
                    pool.observe_tile_groups(image, parents, observer_options={'backend': 'python'})
            self.assertTrue(pool._broken)
            self.assertEqual(pool._processes, [])

    def test_malformed_partial_identity_and_cross_slot_local_fit_are_rejected(self):
        image, prior, _ = self.scene()
        for corruption in ('partial', 'cross_slot'):
            with self.subTest(corruption=corruption), ParentProcessPool(2, backend='python') as pool:
                pool.start()
                receive = pool._receive
                def corrupt(*args, **kwargs):
                    kind, payload = receive(*args, **kwargs)
                    if kind == 'ok':
                        results, fitted, worker = payload
                        if corruption == 'partial':
                            self.assertTrue(results)
                            results = [(True, results[0][1])]
                        else:
                            self.assertTrue(fitted)
                            # A valid observation/parent index still belongs
                            # to the other worker's submitted complete parent.
                            fitted = [(1-fitted[0][0], fitted[0][1])]
                        return kind, (results, fitted, worker)
                    return kind, payload
                with patch.object(pool, '_receive', side_effect=corrupt):
                    with self.assertRaises(BrokenProcessPool):
                        submitted = ([prior] if corruption == 'partial' else
                            [LineGeometry([20., 90.], [140., 90.], 6., 6.),
                             LineGeometry([260., 90.], [380., 90.], 6., 6.)])
                        pool.observe_tile_groups(image, submitted,
                            observer_options={'backend': 'python'}, group_size=2)
                self.assertTrue(pool._broken)
                self.assertEqual(pool._processes, [])


if __name__ == '__main__':
    unittest.main()
