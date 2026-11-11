"""Tile-group ingress and minimal diagnostics preserve synchronous frame data."""
from copy import deepcopy
from concurrent.futures.process import BrokenProcessPool
import pickle
import unittest

import numpy as np

from scripts.benchmarks.benchmark_realtime import compare_results
from tests.integration.test_full_line import frame, frozen_segmenter, priors, world_arguments
from white_line.full_line import FullLineSegmenter
from white_line.independent_process import (_ALPHA_DESCRIPTION, _ALPHA_DESCRIPTION_MAGIC,
    _pack_output, _unpack_output)
from white_line.protection import ProtectedFrameResult


class FullLineDiagnosticsGroupTests(unittest.TestCase):
    def options(self, **extra):
        options = dict(estimate_motion=False, observer_options={'backend': 'python'})
        options.update(extra)
        return options

    def assert_data_exact(self, expected, actual):
        result = compare_results(expected, actual)
        self.assertTrue(result['bitwise_exact'], result)
        self.assertTrue(result['numeric_exact'], result)
        self.assertIsInstance(actual, ProtectedFrameResult)

    def projected(self, *, two=False):
        children, parents = priors(y0=80., y1=160.), priors(y0=0., y1=239.)
        if two:
            children['right_penalty_front'] = priors(x=250., y0=80., y1=160.)['center_midline']
            parents['right_penalty_front'] = priors(x=250., y0=0., y1=239.)['center_midline']
        return dict(priors=children, parent_priors=parents)

    def test_configuration_defaults_validation_and_worker_inheritance(self):
        with FullLineSegmenter(**self.options()) as default:
            self.assertEqual((default.observer_granularity, default.tile_group_size,
                              default.diagnostics_level), ('parent', 4, 'full'))
            self.assertNotIn('diagnostics_level', default.observer_options)
            self.assertNotIn('diagnostics_level', default.warmup_lsd_options)
        for granularity in ('tile_group', 'auto'):
            with FullLineSegmenter(**self.options(observer_execution='process',
                    observer_granularity=granularity, tile_group_size=2, diagnostics_level='minimal')) as core:
                for key in ('observer_granularity', 'tile_group_size', 'diagnostics_level'):
                    self.assertEqual(core._independent_options[key], getattr(core, key))
        for options in ({'observer_granularity': 'tiles'}, {'diagnostics_level': 'none'},
                        {'tile_group_size': 0}, {'tile_group_size': True},
                        {'tile_group_size': 1.5}, {'observer_granularity': 'tile_group'},
                        {'observer_granularity': 'tile_group', 'observer_mode': 'profile',
                         'observer_execution': 'process'}, {'observer_granularity': 'auto'},
                        {'observer_granularity': 'auto', 'observer_mode': 'profile',
                         'observer_execution': 'process'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                FullLineSegmenter(**options)

    def test_single_parent_tile_groups_use_both_workers_and_match_parent_data(self):
        arguments = self.projected()
        with FullLineSegmenter(**self.options(observer_workers=2, observer_execution='process')) as reference:
            expected = reference.process_projected(frame(), 0, 0., **arguments)
        with FullLineSegmenter(**self.options(observer_workers=2, observer_execution='process',
                observer_granularity='tile_group', tile_group_size=1)) as grouped:
            actual = grouped.process_projected(frame(), 0, 0., **arguments)
            self.assert_data_exact(expected, actual)
            detail = actual.diagnostics['process_observers']
            self.assertEqual(detail['execution_scope'], 'tile_groups')
            self.assertEqual(len({worker['pid'] for worker in detail['workers']}), 2)
            self.assertGreaterEqual(detail['block_count'], 2)

    def test_auto_single_parent_uses_both_workers_with_exact_ordered_full_and_minimal_data(self):
        arguments = self.projected()
        for level in ('full', 'minimal'):
            with self.subTest(level=level), FullLineSegmenter(**self.options(
                    observer_workers=2, observer_execution='process')) as reference, \
                    FullLineSegmenter(**self.options(observer_workers=2,
                    observer_execution='process', observer_granularity='auto',
                    tile_group_size=1, diagnostics_level=level)) as automatic:
                for identity in (0, 1):
                    image = np.roll(frame(), identity, axis=1)
                    kwargs = dict(arguments, motion_h=np.eye(3))
                    expected = reference.process_projected(image, identity, identity*33., **kwargs)
                    actual = automatic.process_projected(image, identity, identity*33., **kwargs)
                    self.assert_data_exact(expected, actual)
                    self.assertEqual(actual.diagnostics['history_used'], expected.diagnostics['history_used'])
                    detail = actual.diagnostics['process_observers']
                    self.assertEqual(detail['effective_granularity'], 'tile_group')
                    self.assertEqual(detail['execution_scope'], 'tile_groups')
                    self.assertEqual(len({worker['pid'] for worker in detail['workers']}), 2)

    def test_auto_multiple_parents_keep_original_parent_route_and_exact_data(self):
        arguments = self.projected(two=True)
        for level in ('full', 'minimal'):
            with self.subTest(level=level), FullLineSegmenter(**self.options(
                    observer_workers=2, observer_execution='process')) as reference, \
                    FullLineSegmenter(**self.options(observer_workers=2,
                    observer_execution='process', observer_granularity='auto',
                    diagnostics_level=level)) as automatic:
                expected = reference.process_projected(frame(), 0, 0., **arguments)
                actual = automatic.process_projected(frame(), 0, 0., **arguments)
                self.assert_data_exact(expected, actual)
                detail = actual.diagnostics['process_observers']
                self.assertEqual(detail['effective_granularity'], 'parent')
                self.assertNotEqual(detail.get('execution_scope'), 'tile_groups')
                self.assertEqual(len({worker['pid'] for worker in detail['workers']}), 2)

    def test_two_parents_and_one_worker_fallback_match_the_original_serial_fit(self):
        arguments = self.projected(two=True)
        with FullLineSegmenter(**self.options()) as reference:
            expected = reference.process_projected(frame(), 3, 0., **arguments)
        for workers in (1, 2):
            with self.subTest(workers=workers), FullLineSegmenter(**self.options(
                    observer_workers=workers, observer_execution='process',
                    observer_granularity='tile_group', tile_group_size=1)) as grouped:
                actual = grouped.process_projected(frame(), 3, 0., **arguments)
                self.assert_data_exact(expected, actual)
                if workers == 1:
                    self.assertIsNone(actual.diagnostics['process_observers'])

    def test_minimal_preserves_data_summary_counts_and_omits_debug_collections(self):
        with frozen_segmenter(observer_options={'backend': 'python'}) as full, \
                frozen_segmenter(observer_options={'backend': 'python'}, diagnostics_level='minimal') as minimal:
            expected = full.process(frame(), 0, 0., **world_arguments())
            actual = minimal.process(frame(), 0, 0., **world_arguments())
            self.assert_data_exact(expected, actual)
            self.assertEqual(actual.diagnostics['diagnostics_level'], 'minimal')
            self.assertNotIn('width_profile', actual.diagnostics)
            summary = actual.diagnostics['width_profile_summary']
            self.assertEqual(summary['widths_world'], minimal.width_profile['widths_world'])
            for key, parent in actual.diagnostics['parents'].items():
                full_parent = expected.diagnostics['parents'][key]
                self.assertEqual(parent['confidence'], full_parent['confidence'])
                self.assertEqual(parent['support'], full_parent['support'])
                self.assertNotIn('observed_geometry', parent)
                observed = parent['observation']
                if observed is not None:
                    self.assertNotIn('tiles', observed)
                    for counter in ('block_count', 'pixel_count', 'lsd_calls', 'lsd_segments',
                                    'retained_edges', 'candidate_samples', 'deduplicated_samples'):
                        self.assertEqual(observed[counter], full_parent['observation'][counter])
                    self.assertIn('timings_ms', observed)
                    self.assertIn('uncertainty', observed)
            self.assertLess(len(pickle.dumps(actual)), len(pickle.dumps(expected)))
            summary['widths_world']['center_midline'] = .17
            self.assertEqual(minimal.width_profile['widths_world']['center_midline'], .12)

    def test_minimal_ordered_sequence_keeps_tracking_and_cut_behaviour(self):
        with frozen_segmenter(observer_options={'backend': 'python'}) as full, \
                frozen_segmenter(observer_options={'backend': 'python'}, diagnostics_level='minimal') as minimal:
            for identity, timestamp, cut in ((0, 0., False), (1, 33., False), (0, 0., True)):
                kwargs = dict(world_arguments(), force_cut=cut, motion_h=np.eye(3))
                expected = full.process(frame(), identity, timestamp, **kwargs)
                actual = minimal.process(frame(), identity, timestamp, **kwargs)
                self.assert_data_exact(expected, actual)
                self.assertEqual(actual.diagnostics['history_used'], expected.diagnostics['history_used'])
                self.assertEqual(actual.diagnostics['reset_reason'], expected.diagnostics['reset_reason'])
                self.assertEqual(minimal._frame_id, full._frame_id)

    def test_minimal_independent_nested_process_transport_is_compact_and_owned(self):
        arguments = self.projected()
        with FullLineSegmenter(**self.options(processing_mode='independent')) as reference:
            expected = reference.process_projected(frame(), 9, 0., **arguments)
        with FullLineSegmenter(**self.options(processing_mode='independent', independent_workers=1,
                observer_workers=2, observer_execution='process', observer_granularity='tile_group',
                tile_group_size=1, diagnostics_level='minimal')) as core:
            with self.assertRaises(ValueError):
                core.process_projected(frame(), 4, 0., priors={'center_midline': {
                    'endpoints': [[1., 1.], [1., 1.]], 'widths': [4., 4.]}})
            actual = core.process_projected(frame(), 9, 0., **arguments)
            self.assert_data_exact(expected, actual)
            self.assertEqual(actual.diagnostics['diagnostics_level'], 'minimal')
            transport = actual.diagnostics['independent_process']
            self.assertEqual(transport['output_descriptor_protocol'], 'compact-v1')
            self.assertGreaterEqual(actual.timings_ms['total'], actual.timings_ms['worker_core'])
            self.assertEqual(actual.diagnostics['independent_workers'], 1)
            self.assertEqual(actual.diagnostics['process_observers']['execution_scope'], 'tile_groups')
            self.assertNotIn('tiles', actual.diagnostics['parents']['center_midline']['observation'])
            alpha = actual.regions[0].protection_alpha
            raw = actual.regions[0].raw_protection_alpha
            self.assertFalse(np.shares_memory(alpha, raw))
            snapshot = alpha.copy()
            core.process_projected(frame(), 2, 0., **arguments)
            self.assertEqual(alpha.tobytes(), snapshot.tobytes())
        self.assertEqual(alpha.tobytes(), snapshot.tobytes())

    def test_compact_alpha_descriptors_are_lossless_owned_and_strictly_validated(self):
        with FullLineSegmenter(**self.options()) as core:
            expected = core.process_projected(frame(), 0, 0., **self.projected())
        actual = deepcopy(expected)
        size = sum(getattr(region, key).nbytes for region in actual.regions
                   for key in ('protection_alpha', 'raw_protection_alpha')
                   if getattr(region, key) is not None)
        storage = np.empty(size+16, np.uint8)
        descriptions, copied = _pack_output(actual, storage, compact=True)
        self.assertIsInstance(descriptions, bytes)
        self.assertTrue(descriptions.startswith(_ALPHA_DESCRIPTION_MAGIC))
        self.assertEqual(_unpack_output(actual, storage, descriptions), copied)
        self.assert_data_exact(expected, actual)
        storage.fill(0)
        self.assert_data_exact(expected, actual)
        invalid = [b'', b'bad1', _ALPHA_DESCRIPTION_MAGIC+b'x',
                   _ALPHA_DESCRIPTION_MAGIC+_ALPHA_DESCRIPTION.pack(0, 8, 0, 1, 1),
                   _ALPHA_DESCRIPTION_MAGIC+_ALPHA_DESCRIPTION.pack(0, 0, 0, 2**63, 2**63)]
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(BrokenProcessPool):
                _unpack_output(deepcopy(expected), storage, payload)


if __name__ == '__main__':
    unittest.main()
