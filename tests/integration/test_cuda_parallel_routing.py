"""GPU parallel observer routing; no GPU algorithm accuracy is asserted here."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.integration.test_full_line import exact_observer, frame, observation, priors, world_arguments
from white_line import FullLineSegmenter, LineGeometry


class CudaParallelRoutingTests(unittest.TestCase):
    def test_torch_option_prepares_graphs_and_passes_backend_through_live_entry(self):
        detector = Mock()
        route = Mock(side_effect=lambda image, parents, **options: [None if parent is None else
            observation(parent, no_geometry=True, confidence=0.) for parent in parents])
        modules = {'white_line._torch_parallel': SimpleNamespace(get_detector=lambda: detector),
                   'white_line._cuda_parallel': None, 'white_line._cuda_lsd': None,
                   'white_line.parallel_line': SimpleNamespace(observe_parallel_parents=route)}
        with patch.dict(sys.modules, modules), FullLineSegmenter(estimate_motion=False,
                observer_options={'lsd_backend': 'torch_parallel'}) as core:
            img = frame()
            self.assertEqual(core.start_observers(frame_shape=img.shape)['lsd_backend'], 'torch_parallel')
            detector.prepare.assert_called_once_with(img.shape)
            result = core.process_projected(img, 0, 0., priors=priors())
            self.assertEqual(route.call_args.kwargs['lsd_backend'], 'torch_parallel')
            self.assertEqual(result.regions[0].protection_geometry.to_dict(),
                             result.regions[0].raw_protection_geometry.to_dict())

    def test_live_route_handles_single_multiple_and_empty_slots_without_cpu_lsd(self):
        def estimate(image, physical_priors, *, prepared, **options):
            self.assertIs(prepared.source_frame, image)
            self.assertFalse(options['collect_width_samples'])
            result = []
            for prior in physical_priors:
                value = None if prior is None else observation(prior, dx=1., width=20.)
                if value is not None:
                    value.geometry = LineGeometry(prior.p0 + [.5, 0.], prior.p1 + [1.5, 0.], 20., 20.)
                result.append(value)
            return result

        route, getter = Mock(side_effect=estimate), Mock(return_value=object())
        modules = {'white_line.parallel_line': SimpleNamespace(observe_parallel_parents=route),
                   'white_line._cuda_parallel': SimpleNamespace(get_detector=getter)}
        with patch.dict(sys.modules, modules), \
                patch('white_line.full_line.observe_full_line', side_effect=AssertionError('CPU LSD forbidden')), \
                FullLineSegmenter(estimate_motion=False, processing_mode='independent',
                    observer_options={'lsd_backend': 'cuda_parallel'}) as core:
            startup = core.start_observers()
            self.assertTrue(startup['cuda_parallel_prepared'])
            getter.assert_called_once_with()
            two = dict(priors(), right_penalty_front=priors(x=250.)['center_midline'])
            for index, supplied in enumerate((priors(), two, {})):
                result = core.process_projected(frame(), index, index * 33., priors=supplied)
                self.assertEqual(sum(r.protection_alpha is not None for r in result.regions), len(supplied))
                self.assertFalse(result.diagnostics['history_used'])
                for region in result.regions:
                    if region.protection_alpha is not None:
                        self.assertEqual(region.protection_geometry.width0, 4.)
                        self.assertGreater(np.linalg.norm(region.protection_geometry.direction -
                            region.raw_protection_geometry.direction), 1e-4)
                        self.assertEqual(region.protection_alpha.dtype, np.float32)
                        self.assertIsNone(region.visible_mask)
            self.assertEqual([sum(p is not None for p in call.args[1]) for call in route.call_args_list], [1, 2, 0])

    def test_missing_gpu_evidence_uses_projection_but_gpu_failure_never_calls_cpu_lsd(self):
        route = Mock(side_effect=lambda image, physical_priors, **options: [None if p is None else
            observation(p, no_geometry=True, confidence=0.) for p in physical_priors])
        with patch.dict(sys.modules, {'white_line.parallel_line': SimpleNamespace(observe_parallel_parents=route)}), \
                patch('white_line.full_line.observe_full_line', side_effect=AssertionError('CPU LSD forbidden')), \
                FullLineSegmenter(estimate_motion=False,
                    observer_options={'lsd_backend': 'cuda_parallel'}) as core:
            result = core.process_projected(frame(), 0, 0., priors=priors())
            region = result.regions[0]
            self.assertEqual(region.protection_geometry.to_dict(), region.raw_protection_geometry.to_dict())
            self.assertFalse(result.diagnostics['parents']['center_midline']['observation_used'])
            route.side_effect = RuntimeError('GPU unavailable fixture')
            with self.assertRaisesRegex(RuntimeError, 'GPU unavailable fixture'):
                core.process_projected(frame(), 1, 33., priors=priors())

    def test_width_warmup_is_cpu_only_and_does_not_inherit_parallel_live_options(self):
        with patch.dict(sys.modules, {'white_line.parallel_line': None, 'white_line._cuda_parallel': None}), \
                patch('white_line.full_line.observe_full_line', side_effect=exact_observer) as cpu, \
                FullLineSegmenter(estimate_motion=False, observer_options={
                    'lsd_backend': 'cuda_parallel', 'parallel_only_option': 7}) as core:
            core.observe_warmup(frame(), 0, 0., **world_arguments())
            self.assertEqual(cpu.call_count, 3)
            for call in cpu.call_args_list:
                self.assertNotIn('lsd_backend', call.kwargs)
                self.assertNotIn('parallel_only_option', call.kwargs)
        for extra in ({'observer_workers': 2}, {'observer_execution': 'process'},
                      {'independent_workers': 1}, {'observer_mode': 'profile'},
                      {'warmup_lsd_options': {'lsd_backend': 'cuda'}},
                      {'warmup_lsd_options': {'lsd_backend': 'cuda_parallel'}}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                FullLineSegmenter(observer_options={'lsd_backend': 'cuda_parallel'}, **extra)


if __name__ == '__main__':
    unittest.main()
