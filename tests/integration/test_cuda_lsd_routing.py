"""Routing contracts only; CUDA numeric/device acceptance is tested separately."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scripts.benchmarks.benchmark_realtime import compare_results
from tests.integration.test_full_line import frame, priors, world_arguments
from white_line.full_line import FullLineSegmenter


class CudaLsdRoutingTests(unittest.TestCase):
    def core(self, **options):
        return FullLineSegmenter(estimate_motion=False, **options)

    def test_explicit_detector_preserves_shared_evidence_fit_and_projection_contracts(self):
        oracle = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detector = SimpleNamespace(detect=Mock(side_effect=oracle.detect))
        getter = Mock(return_value=detector)
        fake = SimpleNamespace(get_detector=getter)
        common = dict(backend='python', compute_uncertainty=False)
        with patch.dict(sys.modules, {'white_line._cuda_lsd': fake}), \
                self.core(observer_options=dict(common, lsd_backend='cuda')) as accelerated, \
                self.core(observer_options=common) as reference:
            startup = accelerated.start_observers()
            self.assertTrue(startup['cuda_lsd_prepared'])
            self.assertEqual(startup['lsd_backend'], 'cuda')
            getter.assert_called_once_with()
            warmup = accelerated.observe_warmup(frame(), 0, 0., **world_arguments())
            self.assertTrue(all(r['observation']['lsd_backend'] == 'cuda'
                                for r in warmup['lines'].values()))
            for mode in ('ordered', 'independent'):
                with self.subTest(mode=mode):
                    options = dict(priors=priors(), processing_mode=mode)
                    expected = reference.process_projected(frame(), 1, 33., **options)
                    actual = accelerated.process_projected(frame(), 1, 33., **options)
                    self.assertTrue(compare_results(expected, actual)['bitwise_exact'])
                    observation = actual.diagnostics['parents']['center_midline']['observation']
                    self.assertEqual(observation['evidence_backend'], 'python')
                    self.assertEqual(observation['lsd_backend'], 'cuda')
            self.assertGreater(detector.detect.call_count, 3)

    def test_unavailable_explicit_cuda_raises_without_constructing_cpu_detector(self):
        fake = SimpleNamespace(get_detector=Mock(side_effect=RuntimeError('CUDA unavailable fixture')))
        with patch.dict(sys.modules, {'white_line._cuda_lsd': fake}), \
                patch('white_line.block_lsd.cv2.createLineSegmentDetector',
                      side_effect=AssertionError('CPU fallback is forbidden')), \
                self.core(observer_options={'backend': 'python', 'lsd_backend': 'cuda'}) as core:
            with self.assertRaisesRegex(RuntimeError, 'CUDA unavailable fixture'):
                core.start_observers()
            with self.assertRaisesRegex(RuntimeError, 'CUDA unavailable fixture'):
                core.process_projected(frame(), 0, 0., priors=priors())

    def test_cuda_batch_reuses_exact_ordered_enhanced_tiles_and_skips_empty_evidence(self):
        oracle = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        serial_inputs, batch_inputs = [], []

        def serial(image):
            serial_inputs.append(image.copy())
            return oracle.detect(image)

        def many(images):
            batch_inputs.extend(image.copy() for image in images)
            return [oracle.detect(image) for image in images]

        detector = SimpleNamespace(detect=Mock(side_effect=AssertionError('batch must be used')),
                                   detect_many=Mock(side_effect=many))
        common = dict(backend='python', compute_uncertainty=False, tile_length_px=64)
        arguments = dict(priors=priors(), parent_priors=priors(y0=40., y1=200.))
        with patch('white_line.block_lsd.cv2.createLineSegmentDetector',
                   return_value=SimpleNamespace(detect=serial)), self.core(observer_options=common) as cpu:
            expected = cpu.process_projected(frame(), 0, 0., **arguments)
        with patch.dict(sys.modules, {'white_line._cuda_lsd': SimpleNamespace(get_detector=lambda: detector)}), \
                self.core(observer_options=dict(common, lsd_backend='cuda')) as accelerated:
            actual = accelerated.process_projected(frame(), 0, 0., **arguments)
            self.assertTrue(compare_results(expected, actual)['bitwise_exact'])
            detector.detect_many.assert_called_once()
            self.assertGreater(len(batch_inputs), 1)
            self.assertEqual(len(batch_inputs), len(serial_inputs))
            for before, after in zip(serial_inputs, batch_inputs):
                np.testing.assert_array_equal(before, after)
            observation = actual.diagnostics['parents']['center_midline']['observation']
            self.assertEqual(observation['lsd_batch_calls'], 1)
            self.assertEqual(observation['lsd_batch_tiles'], len(batch_inputs))
            detector.detect_many.reset_mock()
            empty = accelerated.process_projected(frame(), 1, 33.,
                occlusion_mask=np.ones(frame().shape[:2], np.uint8), **arguments)
            detector.detect_many.assert_not_called()
            self.assertEqual(empty.diagnostics['parents']['center_midline']['observation']['lsd_batch_calls'], 0)
            detector.detect.assert_not_called()

    def test_cpu_remains_optional_and_cuda_rejects_process_context_multiplication(self):
        with patch.dict(sys.modules, {'white_line._cuda_lsd': None}), \
                self.core(observer_options={'backend': 'python'}) as core:
            self.assertTrue(core.process_projected(frame(), 0, 0., priors=priors()).regions)
        for backend in ('cuda', 'cuda_optimized'):
            for extra in ({'observer_workers': 2}, {'observer_execution': 'process'},
                          {'independent_workers': 1}, {'observer_mode': 'profile'}):
                with self.subTest(backend=backend, extra=extra), self.assertRaisesRegex(ValueError, 'CUDA LSD'):
                    self.core(observer_options={'lsd_backend': backend}, **extra)

    def test_optimized_route_is_explicit_and_reuses_same_parent_batch(self):
        oracle = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detector = SimpleNamespace(detect=Mock(side_effect=AssertionError('batch required')),
            detect_many=Mock(side_effect=lambda inputs: [oracle.detect(image) for image in inputs]))
        getter = Mock(return_value=detector)
        common = dict(backend='python', compute_uncertainty=False, tile_length_px=64)
        with patch.dict(sys.modules, {'white_line._cuda_lsd': SimpleNamespace(get_detector=getter)}), \
                self.core(observer_options=dict(common, lsd_backend='cuda_optimized')) as optimized, \
                self.core(observer_options=common) as reference:
            startup = optimized.start_observers()
            self.assertEqual(startup['lsd_backend'], 'cuda_optimized')
            getter.assert_called_once_with(optimized=True)
            arguments = dict(priors=priors(), parent_priors=priors(y0=40., y1=200.))
            expected = reference.process_projected(frame(), 0, 0., **arguments)
            actual = optimized.process_projected(frame(), 0, 0., **arguments)
            self.assertTrue(compare_results(expected, actual)['bitwise_exact'])
            self.assertTrue(all(call.kwargs == {'optimized': True} for call in getter.call_args_list))
            detector.detect_many.assert_called_once()
            detector.detect.assert_not_called()
            observation = actual.diagnostics['parents']['center_midline']['observation']
            self.assertEqual(observation['lsd_backend'], 'cuda_optimized')
            self.assertEqual(observation['evidence_backend'], 'python')
            self.assertEqual(observation['lsd_batch_calls'], 1)

    def test_optimized_frame_batch_keeps_parent_slots_fits_and_skipped_evidence(self):
        targets = {key: priors(x=x)['center_midline'] for key, x in
            (('center_midline', 160.), ('left_penalty_front', 70.), ('right_penalty_front', 250.))}
        parents = {key: priors(x=x, y0=40., y1=200.)['center_midline'] for key, x in
            (('center_midline', 160.), ('left_penalty_front', 70.), ('right_penalty_front', 250.))}
        two = {key: value for key, value in targets.items() if key != 'left_penalty_front'}
        two_parents = {key: value for key, value in parents.items() if key in two}
        short = dict(two, center_midline=priors(y0=100., y1=110.)['center_midline'])
        short_parents = dict(two_parents, center_midline=priors(y0=98., y1=112.)['center_midline'])
        for children, support, blocked, detect_only in ((targets, parents, None, False),
                (two, two_parents, None, False), (short, short_parents, None, False),
                (targets, parents, np.ones(frame().shape[:2], np.uint8), False),
                (targets, parents, None, True)):
            with self.subTest(parents=len(support), blocked=blocked is not None, detect_only=detect_only):
                oracle = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
                detector = SimpleNamespace(detect=Mock(side_effect=oracle.detect))
                if not detect_only:
                    detector.detect_many = Mock(side_effect=lambda images: [oracle.detect(i) for i in images])
                getter = Mock(return_value=detector)
                common = dict(backend='python', compute_uncertainty=False, tile_length_px=64)
                with patch.dict(sys.modules, {'white_line._cuda_lsd': SimpleNamespace(get_detector=getter)}), \
                        self.core(observer_options=dict(common, lsd_backend='cuda_optimized')) as optimized, \
                        self.core(observer_options=common) as reference:
                    args = dict(priors=children, parent_priors=support, occlusion_mask=blocked)
                    expected = reference.process_projected(frame(), 0, 0., **args)
                    actual = optimized.process_projected(frame(), 0, 0., **args)
                    self.assertTrue(compare_results(expected, actual)['bitwise_exact'])
                    if not detect_only:
                        self.assertEqual(detector.detect_many.call_count, int(blocked is None))
                        detector.detect.assert_not_called()
                        observations = [p['observation'] for p in actual.diagnostics['parents'].values()
                                        if p['observation'] is not None]
                        self.assertEqual(sum(o.get('lsd_batch_calls', 0) for o in observations), int(blocked is None))
                        self.assertTrue(all(o['lsd_batch_scope'] == 'frame' for o in observations
                                            if 'lsd_batch_calls' in o))


if __name__ == '__main__':
    unittest.main()
