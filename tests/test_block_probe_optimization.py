"""Probe pruning must preserve the retained records of the frozen observer."""
import math
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line import block_lsd
from white_line.baselines.full_line_v1 import block_lsd as frozen
from white_line.observations import LineGeometry


def edge(y, *, slope=0., polarity=1, x0=.125, x1=156.625):
    return dict(x0=x0, x1=x1, y0=y, slope=slope, polarity=polarity,
                edge_contrast=50.)


class BlockProbeOptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def setUp(self):
        self.prior = LineGeometry([12.35, -22.17], [143.75, 573.29], 5., 9.)
        self.gray = np.full((64, 161), 35., np.float32)
        self.valid = np.ones_like(self.gray)
        self.pair_options = dict(radius=30, along_start=109.125, prior=self.prior,
            tile_id=2, sample_spacing=8., search_radius=16., min_contrast=6.,
            max_pair_width=24., min_pair_overlap=24.)
        self.single_options = dict(radius=30, along_start=109.125, prior=self.prior,
            tile_id=2, sample_spacing=8., min_contrast=6., single_edge_max_offset=3.)

    def assert_records_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for current, reference in zip(actual, expected):
            self.assertEqual(current.keys(), reference.keys())
            for key, value in current.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(value, reference[key], err_msg=key)
                else:
                    self.assertEqual(value, reference[key], key)

    def test_impossible_pairs_do_not_sample_pixels(self):
        for first, second in ((edge(30), edge(29, polarity=-1)),
                              (edge(2), edge(3, polarity=-1)),
                              (edge(10), edge(50, polarity=-1))):
            with self.subTest(first=first, second=second), patch.object(
                    block_lsd, '_sample_rows', side_effect=AssertionError('unexpected probe')):
                self.assertEqual(block_lsd._pair_samples(self.gray, self.valid,
                    first, second, **self.pair_options), [])

    def test_fully_occluded_pair_does_not_sample_intensities(self):
        with patch.object(block_lsd, '_sample_rows', wraps=block_lsd._sample_rows) as sample:
            result = block_lsd._pair_samples(self.gray, np.zeros_like(self.valid),
                edge(26), edge(34, polarity=-1), **self.pair_options)
        self.assertEqual(result, [])
        self.assertEqual(sample.call_count, 1)

    def test_pair_records_match_frozen_probes_with_partial_geometry_and_occlusion(self):
        rng = np.random.default_rng(34815)
        yy, xx = np.mgrid[:64, :161]
        accepted = 0
        for index in range(60):
            first = edge(float(rng.uniform(12., 34.)), slope=float(rng.uniform(-.1, .1)))
            second = edge(first['y0'] + float(rng.uniform(.2, 27.)),
                slope=float(rng.uniform(-.1, .1)), polarity=-1)
            top = frozen._edge_y(first, xx)
            bottom = frozen._edge_y(second, xx)
            gray = rng.uniform(32., 36., self.gray.shape).astype(np.float32)
            gray[(yy >= top) & (yy <= bottom)] += 100.
            valid = self.valid.copy()
            valid[20:40, 47:66] = 0
            options = dict(self.pair_options, sample_spacing=(5.5, 8., 11.25)[index % 3])
            expected = frozen._pair_samples(gray, valid, first, second, **options)
            actual = block_lsd._pair_samples(gray, valid, first, second, **options)
            self.assert_records_equal(actual, expected)
            accepted += len(actual)
        self.assertGreater(accepted, 100)

    def test_fully_paired_single_edge_skips_width_interpolation_and_pixels(self):
        candidate = edge(26)
        covered = set(range(-100, 100))
        with patch.object(block_lsd, '_sample_rows', side_effect=AssertionError('unexpected probe')):
            actual = block_lsd._single_samples(self.gray, self.valid, candidate,
                **self.single_options, covered_bins=covered, bin_origin=101.375)
        self.assertEqual(actual, [])

    def test_single_outside_position_gate_does_not_sample_pixels(self):
        with patch.object(block_lsd, '_sample_rows', side_effect=AssertionError('unexpected probe')):
            actual = block_lsd._single_samples(self.gray, self.valid, edge(3), **self.single_options)
        self.assertEqual(actual, [])

    def test_single_records_match_frozen_then_filter_with_fractional_bin_origins(self):
        rng = np.random.default_rng(90571)
        yy, xx = np.mgrid[:64, :161]
        accepted = 0
        for index in range(60):
            polarity = 1 if index % 2 else -1
            candidate = edge(float(rng.uniform(23., 37.)),
                slope=float(rng.uniform(-.06, .06)), polarity=polarity)
            gray = rng.uniform(30., 36., self.gray.shape).astype(np.float32)
            gray[(yy - frozen._edge_y(candidate, xx)) * polarity >= 0] += 100.
            valid = self.valid.copy()
            valid[:, 47:66] = 0
            spacing = (5.5, 8., 11.25)[index % 3]
            origin = (-13.875, 101.375, 109.125)[index % 3]
            options = dict(self.single_options, sample_spacing=spacing)
            expected = frozen._single_samples(gray, valid, candidate, **options)
            covered = {key for key in range(-100, 100) if key % 3 == 0}
            expected = [record for record in expected if
                int(math.floor((record['along'] - origin) / spacing)) not in covered]
            actual = block_lsd._single_samples(gray, valid, candidate, **options,
                covered_bins=covered, bin_origin=origin)
            self.assert_records_equal(actual, expected)
            accepted += len(actual)
        self.assertGreater(accepted, 50)


if __name__ == '__main__':
    unittest.main()
