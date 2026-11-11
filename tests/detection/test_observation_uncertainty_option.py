"""Optional covariance diagnostics must not change line evidence or geometry."""
import unittest
from unittest.mock import patch

import numpy as np

from tests.detection.test_block_lsd import horizontal_scene
from white_line.block_lsd import observe_full_line
from white_line.observations import LineGeometry
from white_line.baselines.weak_v3.observations import LineGeometry as FrozenGeometry


class ObservationUncertaintyOptionTests(unittest.TestCase):
    def prior(self):
        return LineGeometry([20., 96.], [380., 96.], 4., 4.)

    def assert_evidence_exact(self, original, actual):
        if original.geometry is None:
            self.assertIsNone(actual.geometry)
        else:
            self.assertEqual(original.geometry.to_dict(), actual.geometry.to_dict())
        for field in ('confidence', 'support', 'residual_px', 'width_samples'):
            self.assertEqual(getattr(original, field), getattr(actual, field), field)
        for field in ('samples', 'weights'):
            before, after = getattr(original, field), getattr(actual, field)
            self.assertEqual(before.dtype, after.dtype)
            self.assertEqual(before.shape, after.shape)
            self.assertEqual(before.tobytes(), after.tobytes(), field)
        before = {key: value for key, value in original.diagnostics.items()
                  if key not in ('timings_ms', 'uncertainty')}
        after = {key: value for key, value in actual.diagnostics.items()
                 if key not in ('timings_ms', 'uncertainty')}
        self.assertEqual(before, after)
        self.assertEqual(actual.diagnostics['uncertainty'],
                         dict(available=False, calibrated=False, reason='not_requested'))
        self.assertEqual(actual.diagnostics['timings_ms']['uncertainty'], 0.)

    def check_backend(self, backend):
        image, _, _ = horizontal_scene(offset=-3, slope=6.)
        original = observe_full_line(image, self.prior(), backend=backend)
        self.assertIsNotNone(original.geometry, original.diagnostics)
        self.assertTrue(original.diagnostics['uncertainty']['available'])
        with patch('white_line.block_lsd.line_observation_uncertainty',
                   side_effect=AssertionError('uncertainty was computed when disabled')):
            actual = observe_full_line(image, self.prior(), backend=backend, compute_uncertainty=False)
        self.assert_evidence_exact(original, actual)

    def test_python_disabled_uncertainty_preserves_all_fit_evidence(self):
        self.check_backend('python')

    def test_native_disabled_uncertainty_preserves_all_fit_evidence(self):
        from white_line._native_lsd import backend_status
        if not backend_status()['available']:
            self.skipTest('Native backend is not built for this environment')
        self.check_backend('native')

    def test_no_observation_early_returns_keep_evidence_and_explicit_disabled_reason(self):
        image, _, _ = horizontal_scene()
        cases = [dict(prior=self.prior(), occlusion_mask=np.ones(image.shape[:2], np.uint8)),
                 dict(prior=LineGeometry([20., 1000.], [380., 1000.], 4., 4.)),
                 dict(prior=self.prior(), frame=np.full_like(image, 30))]
        for parameters in cases:
            parameters = dict(parameters)
            current = parameters.pop('frame', image)
            with self.subTest(parameters=parameters):
                original = observe_full_line(current, backend='python', **parameters)
                self.assertIsNone(original.geometry)
                with patch('white_line.block_lsd.line_observation_uncertainty',
                           side_effect=AssertionError('unexpected early-return uncertainty')):
                    actual = observe_full_line(current, backend='python',
                                               compute_uncertainty=False, **parameters)
                self.assert_evidence_exact(original, actual)

    def test_option_is_boolean_and_numpy_boolean_is_supported(self):
        image, _, _ = horizontal_scene()
        for invalid in (0, 1, -1, None, 'false', [], np.int64(0)):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, 'compute_uncertainty'):
                observe_full_line(image, self.prior(), backend='python', compute_uncertainty=invalid)
        for accepted in (True, np.bool_(True)):
            result = observe_full_line(image, self.prior(), backend='python', compute_uncertainty=accepted)
            self.assertTrue(result.diagnostics['uncertainty']['available'])
        for accepted in (False, np.bool_(False)):
            result = observe_full_line(image, self.prior(), backend='python', compute_uncertainty=accepted)
            self.assertEqual(result.diagnostics['uncertainty']['reason'], 'not_requested')

    def test_local_geometry_caches_match_frozen_implementation_byte_for_byte(self):
        transforms = [np.eye(3), np.array([[1., 0., 2.25], [0., 1., -3.5]]),
                      np.array([[1.1, .03, 3.], [-.02, .97, 1.], [1e-4, -2e-4, 1.]])]
        rng = np.random.default_rng(67832)
        for index in range(12):
            p0 = rng.uniform(10., 300., 2)
            p1 = p0 + rng.uniform(10., 80., 2)
            widths = rng.uniform(.25, 12., 2)
            current = LineGeometry(p0, p1, *widths)
            original = FrozenGeometry(p0, p1, *widths)
            points = p0 + np.linspace(-.5, 1.5, 9)[:, None] * (p1-p0)
            # Recompute across calls after a public field changes: the cache
            # belongs to a call, never the mutable LineGeometry instance.
            for mutation in (0., 7.25):
                current.p1[0] += mutation
                original.p1[0] += mutation
                self.assertEqual(current.widths_at(points).tobytes(), original.widths_at(points).tobytes())
                for transform in transforms:
                    with self.subTest(index=index, mutation=mutation, transform=transform.tolist()):
                        actual, expected = current.transformed(transform), original.transformed(transform)
                        self.assertEqual(actual.p0.tobytes(), expected.p0.tobytes())
                        self.assertEqual(actual.p1.tobytes(), expected.p1.tobytes())
                        self.assertEqual(np.asarray([actual.width0, actual.width1]).tobytes(),
                                         np.asarray([expected.width0, expected.width1]).tobytes())


if __name__ == '__main__':
    unittest.main()
