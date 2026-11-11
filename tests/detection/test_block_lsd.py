"""Actual OpenCV-LSD observations and their finite-parent/SVD contracts."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.block_lsd import observe_full_line, _sample, _sample_rows
from white_line.observations import LineGeometry
from white_line.observation_preprocessing import prepare_observation_frame


def horizontal_scene(*, width=9, offset=0, slope=0., shape=(180, 400), color=230):
    image = np.full((*shape, 3), (30, 90, 40), np.uint8)
    p0 = np.array([20., 90. + offset])
    p1 = np.array([shape[1] - 20., 90. + offset + slope])
    cv2.line(image, tuple(np.rint(p0).astype(int)), tuple(np.rint(p1).astype(int)),
             (color, color, color), width)
    return image, p0, p1


class BlockLSDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def prior(self, *, y=90., width=4.):
        return LineGeometry([20., y], [380., y], width, width)

    def test_stacked_probes_match_individual_remap_including_invalid_boundaries(self):
        rng = np.random.default_rng(431)
        image = rng.uniform(-5., 250., (30, 40)).astype(np.float32)[:, ::2]
        x = np.array([-2.3, -.01, 0., .5, 5.231, 18.98, 19., 20.01])
        rows = [rng.uniform(-1.5, 31., len(x)) for _ in range(5)]
        stacked = _sample_rows(image, x, rows)
        for index, y in enumerate(rows):
            np.testing.assert_array_equal(stacked[index], _sample(image, x, y))

    def test_double_edges_correct_prior_position_without_changing_its_width(self):
        image, p0, p1 = horizontal_scene()
        prior = self.prior(y=96., width=4.)
        result = observe_full_line(image, prior)
        self.assertIsNotNone(result.geometry, result.diagnostics)
        np.testing.assert_allclose(result.geometry.p0, p0, atol=.8)
        np.testing.assert_allclose(result.geometry.p1, p1, atol=.8)
        self.assertEqual((result.geometry.width0, result.geometry.width1), (4., 4.))
        self.assertGreater(result.confidence, .7)
        self.assertGreater(result.support, .8)
        self.assertGreater(len(result.width_samples), 20)
        # cv2.line(width=9) paints an 11-pixel raster here. The measurement must
        # follow those actual edges rather than returning the 4-pixel prior.
        measured = np.median([item['width_px'] for item in result.width_samples])
        self.assertTrue(9. < measured < 12.)
        self.assertGreater(result.diagnostics['lsd_segments'], 0)
        self.assertEqual(result.diagnostics['single_edge_samples'], 0)
        self.assertGreater(result.diagnostics['timings_ms']['svd'], 0.)
        json.dumps(result.diagnostics, allow_nan=False)

    def test_measured_double_edge_width_is_independent_of_prior_width(self):
        image, _, _ = horizontal_scene()
        narrow = observe_full_line(image, self.prior(width=3.))
        wide = observe_full_line(image, self.prior(width=16.))
        self.assertIsNotNone(narrow.geometry)
        self.assertIsNotNone(wide.geometry)
        measurements = [np.median([item['width_px'] for item in result.width_samples])
                        for result in (narrow, wide)]
        self.assertLess(abs(measurements[0] - measurements[1]), .5)
        self.assertEqual(narrow.geometry.width0, 3.)
        self.assertEqual(wide.geometry.width0, 16.)

    def test_width_samples_carry_their_unit_observed_full_frame_normal(self):
        image, p0, p1 = horizontal_scene(offset=-10, slope=20.)
        result = observe_full_line(image, self.prior())
        self.assertIsNotNone(result.geometry, result.diagnostics)
        direction = (p1 - p0) / np.linalg.norm(p1 - p0)
        normals = np.array([item['normal'] for item in result.width_samples])
        self.assertGreater(len(normals), 20)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-9)
        self.assertLess(np.max(np.abs(normals @ direction)), .025)
        self.assertLess(np.median(normals[:, 0]), -.03)

    def test_sampling_precedes_real_weighted_svd_and_endpoints_stay_finite(self):
        image, p0, p1 = horizontal_scene(offset=-4, slope=8.)
        original_svd = np.linalg.svd
        with patch('white_line.block_lsd.np.linalg.svd', wraps=original_svd) as svd:
            result = observe_full_line(image, self.prior())
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertGreaterEqual(svd.call_count, 2)
        first_matrix = svd.call_args_list[0].args[0]
        self.assertEqual(first_matrix.shape[1], 2)
        self.assertGreater(first_matrix.shape[0], 20)
        np.testing.assert_allclose(result.geometry.p0, p0, atol=1.)
        np.testing.assert_allclose(result.geometry.p1, p1, atol=1.)
        self.assertEqual(result.geometry.p0[0], 20.)
        self.assertEqual(result.geometry.p1[0], 380.)

    def test_overlap_dedup_and_tile_weight_limit(self):
        image, _, _ = horizontal_scene()
        first = observe_full_line(image, self.prior(), overlap_px=24)
        overlapping = observe_full_line(image, self.prior(), overlap_px=120)
        self.assertIsNotNone(overlapping.geometry)
        self.assertGreater(overlapping.diagnostics['duplicate_samples_removed'],
                           first.diagnostics['duplicate_samples_removed'])
        self.assertEqual(len(first.samples), len(overlapping.samples))
        np.testing.assert_allclose(first.geometry.p0, overlapping.geometry.p0, atol=.4)
        self.assertTrue(all(weight <= 1. + 1e-9
            for weight in overlapping.diagnostics['tile_weight_sums'].values()))
        bins = np.floor(((overlapping.samples - self.prior().p0) @ self.prior().direction) / 8.).astype(int)
        self.assertEqual(len(set(bins)), len(bins))

    def test_occlusion_excludes_centre_and_width_samples(self):
        image, _, _ = horizontal_scene()
        occlusion = np.zeros(image.shape[:2], np.uint8)
        occlusion[65:115, 145:215] = 255
        image[65:115, 145:215] = (230, 230, 230)
        result = observe_full_line(image, self.prior(), occlusion_mask=occlusion)
        self.assertIsNotNone(result.geometry, result.diagnostics)
        for point in result.samples:
            x, y = np.rint(point).astype(int)
            self.assertEqual(occlusion[y, x], 0)
        for item in result.width_samples:
            x, y = np.rint(item['position']).astype(int)
            self.assertEqual(occlusion[y, x], 0)
        self.assertLess(result.support, 1.)
        blocked = observe_full_line(image, self.prior(), occlusion_mask=np.ones(image.shape[:2], np.uint8))
        self.assertIsNone(blocked.geometry)
        self.assertEqual(blocked.confidence, 0.)

    def test_single_edge_uses_polarity_and_prior_halfwidth_but_never_measures_width(self):
        image = np.full((180, 400, 3), 35, np.uint8)
        image[86:] = 230
        result = observe_full_line(image, self.prior(width=8.))
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertAlmostEqual(result.geometry.midpoint[1], 89.5, delta=.8)
        self.assertGreater(result.diagnostics['single_edge_samples'], 20)
        self.assertEqual(result.width_samples, [])
        self.assertLess(result.confidence, .65)

    def test_single_edge_with_inconsistent_prior_is_not_reported_as_measured_line(self):
        image = np.full((180, 400, 3), 35, np.uint8)
        image[86:] = 230
        result = observe_full_line(image, self.prior(y=100., width=8.))
        self.assertIsNone(result.geometry)
        self.assertEqual(result.width_samples, [])

    def test_partial_second_edge_does_not_drop_other_single_edge_support(self):
        # The upper edge remains visible over a full 160px tile. A lower edge
        # gradually appears over its left part. Previously the first 4 paired
        # samples discarded all 20 single-edge samples and made the fit fail.
        prior = LineGeometry([20., 90.], [180., 90.], 8., 8.)
        results = []
        for paired_length in (0, 24, 32, 40, 56, 80):
            image = np.full((180, 220, 3), 35, np.uint8)
            image[86:] = 230
            if paired_length:
                image[94:, :20 + paired_length] = 35
            result = observe_full_line(image, prior)
            with self.subTest(paired_length=paired_length):
                self.assertIsNotNone(result.geometry, result.diagnostics)
                self.assertGreaterEqual(result.support, .9)
                self.assertGreater(result.confidence, .5)
                self.assertGreaterEqual(result.diagnostics['single_edge_samples'], 8)
                bins = np.floor(((result.samples - prior.p0) @ prior.direction) / 8.).astype(int)
                self.assertEqual(len(set(bins)), len(bins))
                self.assertTrue(all(total <= 1. + 1e-9
                    for total in result.diagnostics['tile_weight_sums'].values()))
                self.assertEqual(len(result.width_samples), result.diagnostics['paired_samples'])
                self.assertTrue(all(item['position'][0] < 20 + paired_length
                                    for item in result.width_samples))
            results.append(result)
        self.assertEqual(results[0].width_samples, [])
        self.assertGreater(results[2].diagnostics['paired_samples'], 0)
        centers = np.array([result.geometry.midpoint for result in results])
        self.assertLess(float(np.ptp(centers[:, 1])), .5)

    def test_mixed_tile_single_edge_supplement_keeps_original_offset_gate(self):
        image = np.full((180, 220, 3), 35, np.uint8)
        image[86:] = 230
        image[94:, :100] = 35
        # The image's lone upper edge implies y~89.5 for an 8px width, outside
        # the unchanged 3px single-edge gate around this y=96 prior. Valid
        # double-edge centres can still correct the larger prior error.
        result = observe_full_line(image, LineGeometry([20., 96.], [180., 96.], 8., 8.))
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertGreater(result.diagnostics['paired_samples'], 0)
        self.assertEqual(result.diagnostics['single_edge_samples'], 0)
        self.assertTrue(all(item['position'][0] < 100 for item in result.width_samples))

    def test_empty_dark_and_too_far_lines_do_not_turn_prior_into_evidence(self):
        blank = np.full((180, 400, 3), 80, np.uint8)
        dark = blank.copy()
        cv2.line(dark, (20, 90), (380, 90), (20, 20, 20), 9)
        far, _, _ = horizontal_scene(offset=40)
        for image in (blank, dark, far):
            with self.subTest(kind=int(image.sum())):
                result = observe_full_line(image, self.prior())
                self.assertIsNone(result.geometry, result.diagnostics)
                self.assertEqual(result.confidence, 0.)
                self.assertEqual(result.width_samples, [])

    def test_lsd_failure_does_not_fall_back_to_profile_only_fit(self):
        image, _, _ = horizontal_scene()
        class EmptyLSD:
            def detect(self, tile):
                return None, None, None, None
        with patch('white_line.block_lsd.cv2.createLineSegmentDetector', return_value=EmptyLSD()):
            result = observe_full_line(image, self.prior())
        self.assertIsNone(result.geometry)
        self.assertEqual(result.diagnostics['lsd_segments'], 0)
        self.assertEqual(len(result.samples), 0)

    def test_rotated_global_coordinates_and_reversed_endpoint_identity(self):
        image = np.full((360, 260, 3), 50, np.uint8)
        p0, p1 = np.array([100., 20.]), np.array([125., 335.])
        cv2.line(image, tuple(p0.astype(int)), tuple(p1.astype(int)), (220, 220, 220), 7)
        prior = LineGeometry(p1 + [4, 0], p0 + [4, 0], 6., 3.)
        result = observe_full_line(image, prior)
        self.assertIsNotNone(result.geometry, result.diagnostics)
        np.testing.assert_allclose(result.geometry.p0, p1, atol=1.5)
        np.testing.assert_allclose(result.geometry.p1, p0, atol=1.5)
        self.assertEqual((result.geometry.width0, result.geometry.width1), (6., 3.))
        self.assertLess(np.max(np.abs((result.samples - p0) @ np.array([-315., 25.]) / np.hypot(315, 25))), 1.)

    def test_local_contrast_handles_weak_line_without_fixed_white_threshold(self):
        image = np.full((180, 400, 3), 90, np.uint8)
        cv2.line(image, (20, 90), (380, 90), (102, 102, 102), 5)
        result = observe_full_line(image, self.prior())
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertGreater(len(result.width_samples), 10)

    def test_separate_parallel_stripes_do_not_measure_grass_between_as_paint(self):
        image = np.full((180, 400, 3), 45, np.uint8)
        cv2.line(image, (20, 82), (380, 82), (230, 230, 230), 5)
        cv2.line(image, (20, 98), (380, 98), (230, 230, 230), 5)
        result = observe_full_line(image, self.prior(width=4.))
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertGreater(len(result.width_samples), 10)
        self.assertTrue(all(item['width_px'] < 9. for item in result.width_samples))
        self.assertTrue(all(abs(item['position'][1] - 90.) > 5. for item in result.width_samples))

    def test_sparse_and_wrong_angle_evidence_cannot_fit_the_whole_parent(self):
        sparse = np.full((180, 400, 3), 45, np.uint8)
        cv2.line(sparse, (170, 90), (185, 90), (230, 230, 230), 5)
        angled = np.full_like(sparse, 45)
        cv2.line(angled, (20, 45), (380, 135), (230, 230, 230), 5)
        for image in (sparse, angled):
            result = observe_full_line(image, self.prior())
            self.assertIsNone(result.geometry, result.diagnostics)
            self.assertEqual(result.width_samples, [])

    def test_erroneous_endpoint_block_cannot_tilt_the_parent_fit(self):
        image = np.full((180, 600, 3), 45, np.uint8)
        cv2.line(image, (20, 90), (580, 90), (210, 210, 210), 5)
        image[80:100, 20:140] = 45
        cv2.line(image, (20, 101), (140, 101), (240, 240, 240), 5)
        result = observe_full_line(image, LineGeometry([20., 90.], [580., 90.], 7., 7.))
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertAlmostEqual(result.geometry.p0[1], 90., delta=.7)
        self.assertAlmostEqual(result.geometry.p1[1], 90., delta=.7)
        self.assertLess(result.diagnostics['inlier_samples'], len(result.samples))
        self.assertGreater(np.count_nonzero(result.weights == 0), 6)
        self.assertTrue(all(abs(item['position'][1] - 90.) < 1. for item in result.width_samples))

    def test_out_of_frame_and_partially_visible_parent(self):
        image, _, _ = horizontal_scene()
        outside = LineGeometry([-200., -100.], [-100., -100.], 4., 4.)
        self.assertIsNone(observe_full_line(image, outside).geometry)
        partial = LineGeometry([-100., 94.], [500., 94.], 3., 6.)
        result = observe_full_line(image, partial)
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertEqual(result.geometry.p0[0], -100.)
        self.assertEqual(result.geometry.p1[0], 500.)
        self.assertEqual((result.geometry.width0, result.geometry.width1), (3., 6.))
        self.assertAlmostEqual(result.geometry.midpoint[1], 90., delta=1.)

    def test_distant_offscreen_endpoints_do_not_reject_reasonable_visible_fit(self):
        image, _, _ = horizontal_scene(offset=-4, slope=8.)
        prior = LineGeometry([-5000., 90.], [6000., 90.], 4., 4.)
        result = observe_full_line(image, prior)
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertEqual(result.geometry.p0[0], -5000.)
        self.assertEqual(result.geometry.p1[0], 6000.)
        self.assertGreater(max(abs(value) for value in
            result.diagnostics['endpoint_normal_offsets_px']), 16.)
        self.assertLess(max(abs(value) for value in
            result.diagnostics['visible_anchor_normal_offsets_px']), 8.)
        for x, expected_y in ((20., 86.), (380., 94.)):
            t = (x - result.geometry.p0[0]) / (result.geometry.p1[0] - result.geometry.p0[0])
            self.assertAlmostEqual((result.geometry.p0 + t *
                (result.geometry.p1 - result.geometry.p0))[1], expected_y, delta=.8)

    def test_shared_gray_and_results_do_not_alias_inputs(self):
        image, _, _ = horizontal_scene()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        prior = self.prior()
        result = observe_full_line(image, prior, gray_image=gray)
        snapshot = result.samples.copy()
        prior.p0[:] = 0
        gray[:] = 0
        image[:] = 0
        np.testing.assert_array_equal(result.samples, snapshot)
        self.assertNotEqual(result.geometry.p0[0], 0.)

    def test_invalid_configuration(self):
        image, _, _ = horizontal_scene()
        for kwargs in ({'overlap_px': 160}, {'tile_length_px': 10}, {'max_angle_deg': 60},
                       {'search_radius_px': float('nan')}, {'min_support': 1.1},
                       {'occlusion_mask': np.zeros((1, 2))}, {'gray_image': np.zeros((180, 400))}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                observe_full_line(image, self.prior(), **kwargs)
        mutated = self.prior()
        mutated.p0[:] = np.nan
        with self.assertRaises(ValueError):
            observe_full_line(image, mutated)

    def test_default_and_shared_lsd_match_frozen_v1_numeric_outputs(self):
        from white_line.baselines.full_line_v1.block_lsd import observe_full_line as frozen_observe
        from white_line.baselines.full_line_v1.observations import LineGeometry as FrozenGeometry
        image, _, _ = horizontal_scene(offset=-4, slope=8.)
        blocked = np.zeros(image.shape[:2], np.uint8)
        blocked[50:120, 150:195] = 255
        prior = self.prior(width=8.)
        frozen = frozen_observe(image, FrozenGeometry(prior.p0, prior.p1, 8., 8.), occlusion_mask=blocked)
        current = observe_full_line(image, prior, occlusion_mask=blocked)
        shared = observe_full_line(image, prior, prepared=prepare_observation_frame(image, occlusion_mask=blocked))
        for actual in (current, shared):
            self.assertEqual(actual.geometry.to_dict(), frozen.geometry.to_dict())
            self.assertEqual(actual.confidence, frozen.confidence)
            self.assertEqual(actual.support, frozen.support)
            self.assertEqual(actual.residual_px, frozen.residual_px)
            self.assertEqual(actual.width_samples, frozen.width_samples)
            np.testing.assert_array_equal(actual.samples, frozen.samples)
            np.testing.assert_array_equal(actual.weights, frozen.weights)
            self.assertTrue(actual.diagnostics['uncertainty']['available'])


if __name__ == '__main__':
    unittest.main()
