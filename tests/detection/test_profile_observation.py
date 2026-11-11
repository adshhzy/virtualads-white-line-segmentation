"""Image-evidence, fixed-width and shared-preparation contracts for profiles."""
import json
import unittest
import warnings
from unittest.mock import patch

import cv2
import numpy as np

from white_line.block_lsd import observe_full_line
from white_line.observation_preprocessing import prepare_observation_frame, line_observation_uncertainty
from white_line.observations import LineGeometry
from white_line.profile_observation import (observe_profile_line, observe_lsd_profile_line,
    _profile_centres, _masked_row_median, _finite_median)


class ProfileObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def scene(self, *, width=9, color=220, begin=20, end=380):
        image = np.full((180, 400, 3), 45, np.uint8)
        cv2.line(image, (begin, 90), (end, 90), (color,)*3, width)
        return image

    def prior(self, y=96.):
        return LineGeometry([20., y], [380., y], 4., 7.)

    def test_finite_medians_preserve_odd_even_ragged_sample_sets(self):
        rng = np.random.default_rng(649)
        values = rng.uniform(-200., 255., (24, 47)).astype(np.float32)
        valid = np.zeros(values.shape, bool)
        for index, row in enumerate(valid):
            row[rng.choice(len(row), index+1, replace=False)] = True
        expected = np.array([np.median(row[keep]) for row, keep in zip(values, valid)], np.float32)
        np.testing.assert_array_equal(_masked_row_median(values, valid), expected)
        for row, keep, median in zip(values, valid, expected):
            self.assertEqual(_finite_median(row[keep]), float(median))
        offsets = np.arange(values.shape[1], dtype=np.float32)[None, :]*.5-10.
        np.testing.assert_array_equal(_masked_row_median(offsets, valid),
            [np.median(offsets[0, keep]) for keep in valid])

    def test_profile_centres_correct_position_keep_widths_and_do_not_measure_width(self):
        image = self.scene()
        with patch('white_line.block_lsd.cv2.createLineSegmentDetector', side_effect=AssertionError('no LSD expected')):
            result = observe_profile_line(image, self.prior())
        self.assertIsNotNone(result.geometry, result.diagnostics)
        np.testing.assert_allclose([result.geometry.p0[1], result.geometry.p1[1]], 90., atol=.3)
        self.assertEqual((result.geometry.width0, result.geometry.width1), (4., 7.))
        self.assertEqual(result.width_samples, [])
        self.assertEqual(result.diagnostics['lsd_segments'], 0)
        self.assertTrue(result.diagnostics['uncertainty']['available'])
        json.dumps(result.diagnostics, allow_nan=False)

    def test_blurred_weak_line_and_sloped_background_keep_observed_center(self):
        blurred = cv2.GaussianBlur(self.scene(width=5, color=100), (0, 0), 2.)
        gradient = np.repeat(np.clip(40.+.5*np.arange(180), 0, 255).astype(np.uint8)[:, None, None], 400, axis=1)
        gradient = np.repeat(gradient, 3, axis=2)
        gradient[87:94, 20:381] += 50
        for image in (blurred, gradient):
            result = observe_profile_line(image, self.prior())
            self.assertIsNotNone(result.geometry, result.diagnostics)
            self.assertAlmostEqual(result.geometry.midpoint[1], 90., delta=.5)

    def test_subpixel_motion_is_observed_without_integer_center_steps(self):
        y = np.arange(180.)[:, None]
        expected = np.array([89.8, 90., 90.2, 90.4, 90.6, 90.8])
        for observer in (observe_profile_line, observe_lsd_profile_line):
            observed = []
            for center in expected:
                gray = np.repeat((45+150*np.exp(-.5*((y-center)/2.)**2)).astype(np.uint8), 400, axis=1)
                image = np.repeat(gray[..., None], 3, axis=2)
                result = observer(image, LineGeometry([20., 94.], [380., 94.], 4., 4.))
                self.assertIsNotNone(result.geometry, result.diagnostics)
                observed.append(result.geometry.midpoint[1])
            np.testing.assert_allclose(observed, expected, atol=.03)
            self.assertTrue(np.all(np.diff(observed) > .15))

    def test_rotated_reversed_parent_keeps_global_coordinates_and_width_identity(self):
        image = np.full((360, 260, 3), 45, np.uint8)
        cv2.line(image, (100, 20), (125, 335), (220,)*3, 7)
        prior = LineGeometry([129., 335.], [104., 20.], 6., 3.)
        result = observe_profile_line(image, prior)
        self.assertIsNotNone(result.geometry, result.diagnostics)
        np.testing.assert_allclose(result.geometry.p0, [125., 335.], atol=.8)
        np.testing.assert_allclose(result.geometry.p1, [100., 20.], atol=.8)
        self.assertEqual((result.geometry.width0, result.geometry.width1), (6., 3.))

    def test_blank_dark_single_edge_and_ambiguous_parallel_lines_fail(self):
        blank = np.full((180, 400, 3), 90, np.uint8)
        dark = blank.copy()
        cv2.line(dark, (20, 90), (380, 90), (20,)*3, 9)
        single = np.full_like(blank, 35)
        single[86:] = 230
        ambiguous = np.full_like(blank, 45)
        for y in (82, 98):
            cv2.line(ambiguous, (20, y), (380, y), (230,)*3, 5)
        for image in (blank, dark, single, ambiguous):
            result = observe_profile_line(image, LineGeometry([20., 90.], [380., 90.], 8., 8.))
            self.assertIsNone(result.geometry, result.diagnostics)
            self.assertEqual(result.width_samples, [])

    def test_occlusion_excludes_profiles_and_full_occlusion_is_failure(self):
        image = self.scene()
        blocked = np.zeros(image.shape[:2], np.uint8)
        blocked[55:125, 140:210] = 255
        image[55:125, 140:210] = (230, 30, 30)
        result = observe_profile_line(image, self.prior(), occlusion_mask=blocked)
        self.assertIsNotNone(result.geometry, result.diagnostics)
        self.assertTrue(all(blocked[int(round(y)), int(round(x))] == 0 for x, y in result.samples))
        self.assertLess(result.support, 1.)
        full = observe_profile_line(image, self.prior(), occlusion_mask=np.ones_like(blocked))
        self.assertIsNone(full.geometry)

    def test_hybrid_refines_lsd_and_retains_only_original_lsd_width_samples(self):
        image = self.scene()
        prior = self.prior()
        original = observe_full_line(image, prior)
        result = observe_lsd_profile_line(image, prior)
        self.assertTrue(result.diagnostics['refinement_used'], result.diagnostics)
        self.assertAlmostEqual(result.geometry.midpoint[1], 90., delta=.15)
        self.assertEqual(result.width_samples, original.width_samples)
        self.assertEqual((result.geometry.width0, result.geometry.width1), (4., 7.))
        self.assertGreater(result.diagnostics['timings_ms']['profile'], 0.)
        self.assertGreater(result.diagnostics['timings_ms']['lsd_total'], 0.)

    def test_hybrid_does_not_invent_success_after_failed_lsd(self):
        image = self.scene()
        class EmptyLSD:
            def detect(self, tile):
                return None, None, None, None
        with patch('white_line.block_lsd.cv2.createLineSegmentDetector', return_value=EmptyLSD()):
            result = observe_lsd_profile_line(image, self.prior())
        self.assertIsNone(result.geometry)
        self.assertEqual(result.diagnostics['refinement_reason'], 'lsd_observation_failed')
        self.assertEqual(result.diagnostics['timings_ms']['profile'], 0.)

    def test_hybrid_insufficient_two_edge_profiles_fall_back_to_single_edge_lsd(self):
        image = np.full((180, 400, 3), 35, np.uint8)
        image[86:] = 230
        prior = LineGeometry([20., 90.], [380., 90.], 8., 8.)
        original = observe_full_line(image, prior)
        result = observe_lsd_profile_line(image, prior)
        self.assertIsNotNone(result.geometry)
        self.assertFalse(result.diagnostics['refinement_used'])
        self.assertEqual(result.geometry.to_dict(), original.geometry.to_dict())
        self.assertEqual(result.confidence, original.confidence)
        self.assertEqual(result.width_samples, [])

    def test_profile_budget_spans_parent_without_reducing_coverage_by_sampling_density(self):
        image = self.scene()
        for observer in (observe_profile_line, observe_lsd_profile_line):
            result = observer(image, self.prior(), max_profiles=12)
            self.assertIsNotNone(result.geometry, result.diagnostics)
            details = result.diagnostics.get('refinement', result.diagnostics)
            self.assertEqual(details['profiles_attempted'], 12)
            self.assertGreater(result.support, .9)
            self.assertGreater(np.ptp(result.samples[:, 0]), 340.)

    def test_batched_profile_rows_are_independent_under_permutation_and_occlusion(self):
        image = self.scene(width=7)
        blocked = np.zeros(image.shape[:2], np.uint8)
        blocked[65:120, 155:220] = 255
        prior = LineGeometry([20., 94.], [380., 94.], 6., 6.)
        shared = prepare_observation_frame(image, occlusion_mask=blocked)
        centers = prior.p0 + np.linspace(.01, .99, 32)[:, None]*(prior.p1-prior.p0)
        order = np.random.default_rng(34).permutation(len(centers))
        kwargs = dict(radius=16., min_contrast=7., normal_step=.5)
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            original, original_diagnostic = _profile_centres(shared, prior, centers, prior.normal, **kwargs)
            shuffled, shuffled_diagnostic = _profile_centres(shared, prior, centers[order], prior.normal, **kwargs)
        self.assertEqual(emitted, [])
        self.assertEqual(original_diagnostic, shuffled_diagnostic)
        self.assertGreater(original_diagnostic['profile_rejections']['background'], 0)
        self.assertGreater(len(original), 15)
        for expected, actual in zip(sorted(original, key=lambda item: item['along']),
                                    sorted(shuffled, key=lambda item: item['along'])):
            np.testing.assert_array_equal(actual['point'], expected['point'])
            self.assertEqual(actual['quality'], expected['quality'])
            self.assertEqual(actual['profile_shift_px'], expected['profile_shift_px'])
            self.assertEqual(actual['along'], expected['along'])

    def test_shared_frame_is_owned_validated_once_and_matches_standalone(self):
        image = self.scene()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blocked = np.zeros(image.shape[:2], np.uint8)
        blocked[20:40, 30:50] = 255
        shared = prepare_observation_frame(image, gray_image=gray, occlusion_mask=blocked)
        gray[:] = 0
        blocked[:] = 255
        self.assertFalse(shared.gray.flags.writeable)
        self.assertFalse(shared.blocked.flags.writeable)
        self.assertEqual(shared.blocked[90, 100], 0.)
        with patch('white_line.observation_preprocessing.prepare_observation_frame', side_effect=AssertionError('must reuse')):
            for observer in (observe_full_line, observe_profile_line, observe_lsd_profile_line):
                self.assertIsNotNone(observer(image, self.prior(), prepared=shared).geometry)
        for observer in (observe_full_line, observe_profile_line, observe_lsd_profile_line):
            with self.assertRaises(ValueError):
                observer(image, self.prior(), prepared=shared, occlusion_mask=blocked)
            with self.assertRaises(ValueError):
                observer(image.copy(), self.prior(), prepared=shared)

    def test_less_spatial_support_increases_anchor_uncertainty(self):
        full = observe_profile_line(self.scene(), self.prior())
        partial = observe_profile_line(self.scene(begin=150, end=250), self.prior())
        self.assertIsNotNone(partial.geometry, partial.diagnostics)
        u_full, u_partial = [result.diagnostics['uncertainty'] for result in (full, partial)]
        self.assertGreater(max(u_partial['anchor_std_px']), max(u_full['anchor_std_px']))
        self.assertGreater(u_partial['angle_std_rad'], u_full['angle_std_rad'])
        self.assertLess(u_partial['span_fraction'], u_full['span_fraction'])

    def test_duplicating_samples_inside_blocks_does_not_create_independent_certainty(self):
        prior = LineGeometry([20., 90.], [380., 90.], 4., 4.)
        points = np.column_stack((np.arange(20., 381., 10.), np.full(37, 90.)))
        weights = np.ones(len(points))
        blocks = np.floor((points[:, 0]-20)/160).astype(int)
        anchors = np.stack((prior.p0, prior.p1))
        first = line_observation_uncertainty(prior, prior, points, weights, blocks, anchors)
        duplicated = line_observation_uncertainty(prior, prior, np.repeat(points, 3, axis=0),
            np.repeat(weights, 3), np.repeat(blocks, 3), anchors)
        np.testing.assert_allclose(first['anchor_covariance_px2'], duplicated['anchor_covariance_px2'], atol=1e-14)


if __name__ == '__main__':
    unittest.main()
