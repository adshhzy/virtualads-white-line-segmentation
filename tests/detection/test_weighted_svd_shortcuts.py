"""Exact SVD shortcut regression against the committed bffc10c oracle."""
import unittest
from unittest.mock import patch

import numpy as np

from tests.fixtures import weighted_svd_bffc10c as frozen
from white_line import block_lsd as live


class WeightedSVDShortcutTests(unittest.TestCase):
    def assert_same_result_or_error(self, samples, weights, tiles, threshold=2.):
        def invoke(function):
            try:
                with np.errstate(all='ignore'):
                    return function(samples.copy(), weights.copy(), tiles.copy(), threshold), None
            except Exception as error:
                return None, (type(error), str(error))
        expected, original_error = invoke(frozen._robust_weighted_svd)
        actual, current_error = invoke(live._robust_weighted_svd)
        self.assertEqual(original_error, current_error)
        if original_error is not None:
            return
        for before, after in zip(expected[:4], actual[:4]):
            self.assertEqual(before.dtype, after.dtype)
            self.assertEqual(before.shape, after.shape)
            self.assertEqual(before.tobytes(), after.tobytes())
        self.assertEqual(expected[4], actual[4])

    def scene(self, seed, *, noise=0., outliers=False):
        rng = np.random.default_rng(seed)
        along = np.linspace(-200., 200., 48)
        angle = rng.uniform(-np.pi, np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        samples = rng.uniform(-500., 500., 2) + along[:, None]*direction
        samples += rng.normal(0., noise, (48, 1))*normal
        if outliers:
            samples[:8] += 12.*normal
        weights = rng.uniform(.01, .1, 48).astype(np.float64)
        tiles = np.repeat(np.arange(6), 8)
        return samples, weights, tiles

    def test_clean_noisy_and_outlier_scenes_match_frozen_bytes(self):
        for seed in range(20):
            for noise, outliers in ((0., False), (.15, False), (.8, False), (.15, True), (2., True)):
                with self.subTest(seed=seed, noise=noise, outliers=outliers):
                    self.assert_same_result_or_error(*self.scene(seed, noise=noise, outliers=outliers))

    def test_extreme_zero_and_non_float64_weights_keep_legacy_paths(self):
        samples, weights, tiles = self.scene(910, noise=.05)
        cases = [weights.copy(), weights.copy(), weights.copy(), weights.astype(np.float32),
                 weights.copy(), np.zeros_like(weights)]
        cases[0][0] = 1e-300
        cases[1][:8] = 0.
        cases[2][::3] = 0.
        cases[4][:8] = 1e-300
        for current in cases:
            with self.subTest(dtype=current.dtype.str, minimum=float(current.min())):
                self.assert_same_result_or_error(samples, current, tiles)

    def test_degenerate_tiles_and_near_degenerate_global_preserve_original_errors(self):
        # A global full-consensus fit does not make every local tile valid.
        samples = np.array([[0., 0.]]*6 + [[1., 0.], [2., 0.]])
        weights = np.full(8, .1)
        tiles = np.array([0]*6 + [1]*2)
        with self.assertRaisesRegex(ValueError, 'Centre samples'):
            frozen._robust_weighted_svd(samples, weights, tiles, 2.)
        self.assert_same_result_or_error(samples, weights, tiles)
        for scale in (0., 1e-10, 1e-7, 1e-4):
            current = np.column_stack((np.arange(48)*scale, np.zeros(48)))
            self.assert_same_result_or_error(current, np.full(48, .01), np.repeat(np.arange(6), 8))

    def test_conservative_guard_falls_back_for_tiny_large_and_badly_scaled_inputs(self):
        samples, weights, tiles = self.scene(218, noise=.1)
        for points, current_weights in ((samples*1e-6, weights), (samples+1e8, weights),
                                       (samples, weights*1e-8), (samples, weights*100.)):
            with self.subTest(sample_scale=float(np.max(np.abs(points))), minimum=float(current_weights.min())):
                self.assert_same_result_or_error(points, current_weights, tiles)
        # N above the guard limit remains a complete legacy seed search.
        large = np.column_stack((np.linspace(0., 400., 4100), np.zeros(4100)))
        self.assert_same_result_or_error(large, np.full(4100, .01), np.zeros(4100, int))

    def test_clean_shortcuts_reduce_svd_calls_without_changing_any_output(self):
        samples, weights, tiles = self.scene(552)
        with patch.object(frozen, '_weighted_svd', wraps=frozen._weighted_svd) as original_svd:
            expected = frozen._robust_weighted_svd(samples, weights, tiles, 2.)
        with patch.object(live, '_weighted_svd', wraps=live._weighted_svd) as current_svd:
            actual = live._robust_weighted_svd(samples, weights, tiles, 2.)
        self.assertLess(current_svd.call_count, original_svd.call_count)
        self.assertEqual(current_svd.call_count, 3)  # Global seed, one IRLS, final inlier fit.
        for before, after in zip(expected[:4], actual[:4]):
            self.assertEqual(before.tobytes(), after.tobytes())
        self.assertEqual(expected[4], actual[4])

    def test_weighted_svd_itself_matches_frozen_bytes(self):
        for seed in range(8):
            samples, weights, _ = self.scene(seed, noise=.5)
            expected, actual = frozen._weighted_svd(samples, weights), live._weighted_svd(samples, weights)
            for before, after in zip(expected, actual):
                self.assertEqual(before.tobytes(), after.tobytes())


if __name__ == '__main__':
    unittest.main()
