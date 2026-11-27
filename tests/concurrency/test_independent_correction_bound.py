"""Stateless bounded and full-evidence corrections use only the current frame."""
from threading import Barrier, Thread
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.block_lsd import BlockLineObservation
from white_line.full_line import FullLineSegmenter
from white_line.observations import LineGeometry


def controlled_observation(geometry, confidence=.95):
    return BlockLineObservation(geometry, confidence, .9, .1,
        np.empty((0, 2)), np.empty(0), diagnostics={'reason': 'controlled_position_evidence'})


def corners(geometry):
    normal = geometry.normal
    return np.stack((geometry.p0 - .5 * geometry.width0 * normal,
                     geometry.p0 + .5 * geometry.width0 * normal,
                     geometry.p1 - .5 * geometry.width1 * normal,
                     geometry.p1 + .5 * geometry.width1 * normal))


def result_fingerprint(result):
    values = []
    for region in result.regions:
        geometry = region.protection_geometry
        values.append((region.region_id, region.status, region.bbox,
            None if geometry is None else (geometry.p0.tobytes(), geometry.p1.tobytes(),
                                            geometry.width0, geometry.width1),
            None if region.protection_alpha is None else
                (region.protection_alpha.shape, region.protection_alpha.dtype.str,
                 region.protection_alpha.tobytes(), region.raw_protection_alpha.tobytes())))
    return tuple(values)


def image_and_priors(x=160., width=6.):
    image = np.full((180, 320, 3), (30, 90, 40), np.uint8)
    cv2.line(image, (160, 20), (160, 160), (230, 230, 230), 7)
    parents = {'center_midline': {'endpoints': [[x, 20.], [x, 160.]],
                                  'widths': [width, width]}}
    children = {'center_midline': {'endpoints': [[x, 65.], [x, 115.]],
                                   'widths': [width, width]}}
    return image, dict(priors=children, parent_priors=parents)


class IndependentCorrectionBoundTests(unittest.TestCase):
    def test_high_confidence_small_correction_is_not_biased_towards_projection(self):
        prior = LineGeometry([160., 20.], [160., 160.], 3., 3.)
        target = LineGeometry([160., 65.], [160., 115.], 3., 3.)
        observed = controlled_observation(LineGeometry([162.5, 20.], [162.5, 160.], 3., 3.))
        with FullLineSegmenter(estimate_motion=False) as core:
            stable, correction, detail = core._independent_correction(prior, observed, target, (180, 320, 3))
        self.assertEqual(detail['independent_correction_limit_px'], 4.)
        self.assertEqual(detail['correction_linear_range_px'], 3.)
        self.assertAlmostEqual(detail['applied_correction_bound_px'], 2.5, places=12)
        np.testing.assert_allclose(stable.p0, observed.geometry.p0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(correction[:2, 2], [2.5, 0.], rtol=0, atol=1e-12)

    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def core(self, **options):
        settings = dict(estimate_motion=False, processing_mode='independent',
                        observer_options={'backend': 'python', 'compute_uncertainty': False},
                        raster_backend='python')
        settings.update(options)
        return FullLineSegmenter(**settings)

    def test_confidence_near_old_quarter_gate_has_continuous_small_correction(self):
        prior = LineGeometry([20., 90.], [300., 90.], 4., 4.)
        target = LineGeometry([130., 90.], [190., 90.], 4., 4.)
        measured = LineGeometry([20., 97.], [300., 97.], 4., 4.)
        point = np.r_[target.midpoint, 1.]
        with self.core() as core:
            _, low, low_detail = core._independent_correction(
                prior, controlled_observation(measured, .249), target, (180, 320, 3))
            _, high, high_detail = core._independent_correction(
                prior, controlled_observation(measured, .251), target, (180, 320, 3))
            _, floor, floor_detail = core._independent_correction(
                prior, controlled_observation(measured, .15), target, (180, 320, 3))
        self.assertTrue(low_detail['observation_used'])
        self.assertTrue(high_detail['observation_used'])
        self.assertGreater(np.linalg.norm((low @ point)[:2] - point[:2]), 0.)
        self.assertLess(np.linalg.norm((high @ point)[:2] - (low @ point)[:2]), .02)
        self.assertLess(low_detail['confidence_weight'], high_detail['confidence_weight'])
        np.testing.assert_array_equal(floor, np.eye(3))
        self.assertFalse(floor_detail['observation_used'])

    def test_short_wide_target_rotates_all_four_corners_within_cap(self):
        prior = LineGeometry([20., 80.], [140., 80.], 56., 60.)
        target = LineGeometry([76., 80.], [84., 80.], 56., 60.)
        angle = np.deg2rad(7.)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        measured = (np.stack((prior.p0, prior.p1)) - target.midpoint) @ rotation.T
        measured += target.midpoint + np.array([5., 6.])
        observed = controlled_observation(LineGeometry(*measured, 56., 60.))
        with self.core(independent_correction_px=.8) as core:
            stable, matrix, detail = core._independent_correction(
                prior, observed, target, (180, 320, 3))
            moved_corners = (np.c_[corners(target), np.ones(4)] @ matrix.T)[:, :2]
            moved_points = (np.c_[np.stack((target.p0, target.p1)), np.ones(2)] @ matrix.T)[:, :2]
            corrected = LineGeometry(*moved_points, target.width0, target.width1)
        self.assertGreater(abs(matrix[1, 0]), 0.)
        self.assertLessEqual(np.max(np.linalg.norm(moved_corners - corners(target), axis=1)), .8 + 1e-10)
        self.assertLessEqual(detail['applied_correction_bound_px'], .8 + 1e-10)
        self.assertAlmostEqual(corrected.length, target.length, places=12)
        self.assertEqual((corrected.width0, corrected.width1), (56., 60.))
        self.assertEqual((stable.width0, stable.width1), (prior.width0, prior.width1))
        np.testing.assert_allclose(corners(corrected), moved_corners, atol=1e-12)

    def test_width_relative_cap_is_applied_to_visible_target_not_wide_parent(self):
        prior = LineGeometry([20., 90.], [300., 90.], 40., 40.)
        target = LineGeometry([130., 90.], [190., 90.], 2., 2.)
        measured = LineGeometry([20., 98.], [300., 98.], 40., 40.)
        with self.core(independent_correction_px=2., independent_correction_width_ratio=.25) as core:
            _, _, detail = core._independent_correction(
                prior, controlled_observation(measured), target, (180, 320, 3))
        self.assertEqual(detail['independent_correction_limit_px'], .5)
        self.assertLessEqual(detail['applied_correction_bound_px'], .5)

    def test_repeated_frames_are_exact_after_unrelated_and_concurrent_out_of_order_calls(self):
        image, arguments = image_and_priors()
        images = [image.copy() for _ in range(3)]
        for value, current in zip((28, 34, 31), images):
            current[0, 0, 0] = value
        snapshots = [current.copy() for current in images]

        def observe(current, prior, **unused):
            offset = float(current[0, 0, 0]) - 30.
            geometry = LineGeometry(prior.p0 + [offset, 0.], prior.p1 + [offset, 0.],
                                    prior.width0, prior.width1)
            return controlled_observation(geometry)

        with self.core() as core, patch('white_line.full_line.observe_full_line', side_effect=observe):
            expected = core.process_projected(images[0], 7, 0., **arguments)
            core.process_projected(images[1], 999, 1000., **arguments)
            again = core.process_projected(images[0], 7, 0., **arguments)
            self.assertEqual(result_fingerprint(expected), result_fingerprint(again))
            gate = Barrier(4, timeout=10.)
            selections = (0, 2, 1, 0)
            results, failures = [None] * 4, []

            def call(index):
                try:
                    gate.wait()
                    results[index] = core.process_projected(images[selections[index]],
                        (7, 2, 5, 7)[index], (0., 90., 30., 0.)[index], **arguments)
                except BaseException as error:
                    failures.append(error)

            callers = [Thread(target=call, args=(index,)) for index in range(4)]
            for caller in callers:
                caller.start()
            for caller in callers:
                caller.join(timeout=15.)
            self.assertFalse(any(caller.is_alive() for caller in callers))
            if failures:
                raise failures[0]
            self.assertEqual(result_fingerprint(expected), result_fingerprint(results[0]))
            self.assertEqual(result_fingerprint(expected), result_fingerprint(results[3]))
            self.assertFalse(any(result.diagnostics['history_used'] for result in results))
            self.assertIsNone(core._frame_id)
            self.assertEqual(core._history, {})
            self.assertEqual(core._last_observed, {})
        for current, saved in zip(images, snapshots):
            np.testing.assert_array_equal(current, saved)

    def test_process_worker_inherits_custom_bound_and_strict_raster_options(self):
        image, arguments = image_and_priors(x=164.)
        options = dict(independent_correction_px=.35, independent_correction_width_ratio=.2,
                       protection_policy='strict', inside_feather_px=.2)
        with self.core(**options) as direct:
            expected = direct.process_projected(image, 4, 0., **arguments)
        with self.core(independent_workers=1, **options) as worker:
            for key, value in options.items():
                self.assertEqual(worker._independent_options[key], value)
            worker.start_observers(processing_mode='independent', frame_shape=image.shape)
            actual = worker.process_projected(image, 4, 0., **arguments)
        self.assertEqual(result_fingerprint(expected), result_fingerprint(actual))
        self.assertIn('independent_process', actual.diagnostics)
        for key, value in options.items():
            self.assertEqual(actual.diagnostics[key], value)
        self.assertLessEqual(actual.diagnostics['parents']['center_midline']['applied_correction_bound_px'], .35)

    def test_zero_cap_preserves_exact_projection_even_with_strong_displaced_evidence(self):
        image, arguments = image_and_priors()

        def displaced(current, prior, **unused):
            return controlled_observation(LineGeometry(prior.p0 + [10., 0.], prior.p1 + [10., 0.],
                                                       prior.width0, prior.width1))

        with self.core(independent_correction_px=0.) as core, patch(
                'white_line.full_line.observe_full_line', side_effect=displaced):
            result = core.process_projected(image, 0, 0., **arguments)
        region = result.regions[0]
        np.testing.assert_array_equal(region.protection_geometry.p0, region.raw_protection_geometry.p0)
        np.testing.assert_array_equal(region.protection_geometry.p1, region.raw_protection_geometry.p1)
        np.testing.assert_array_equal(region.protection_alpha, region.raw_protection_alpha)
        self.assertEqual(result.diagnostics['parents']['center_midline']['reason'], 'independent_projection_only')
        self.assertFalse(result.diagnostics['history_used'])

    def test_evidence_uses_full_rigid_fit_and_preserves_child_width_and_length(self):
        image, arguments = image_and_priors()
        child = arguments['priors']['center_midline']
        child['widths'] = [3., 5.]
        measured = LineGeometry([182., 20.], [196., 160.], 12., 14.)
        with self.core(independent_correction_mode='evidence', diagnostics_level='minimal') as core, patch(
                'white_line.full_line.observe_full_line', return_value=controlled_observation(measured, .15)):
            result = core.process_projected(image, 5, 0., **arguments)
        region = result.regions[0]
        fitted = region.protection_geometry
        endpoints = np.stack((fitted.p0, fitted.p1))
        np.testing.assert_allclose((endpoints - measured.p0) @ measured.normal, 0., atol=1e-12)
        np.testing.assert_allclose(fitted.direction, measured.direction, atol=1e-12)
        self.assertAlmostEqual(fitted.length, 50.)
        self.assertEqual((fitted.width0, fitted.width1), (3., 5.))
        detail = result.diagnostics['parents']['center_midline']
        self.assertGreater(detail['applied_correction_bound_px'], 16.)
        self.assertEqual(detail['correction_scale'], 1.)
        self.assertEqual(detail['confidence_weight'], 1.)
        self.assertIsNone(detail['independent_correction_limit_px'])
        self.assertEqual(detail['independent_correction_mode'], 'evidence')
        self.assertTrue(detail['observation_used'])
        self.assertFalse(result.diagnostics['history_used'])

    def test_evidence_rejects_missing_and_ineligible_fits(self):
        image, arguments = image_and_priors()
        displaced = LineGeometry([178., 20.], [178., 160.], 6., 6.)
        with self.core(independent_correction_mode='evidence') as core:
            for measured, confidence in ((None, .8), (displaced, .149), (displaced, np.nan)):
                with self.subTest(confidence=confidence), patch('white_line.full_line.observe_full_line',
                        return_value=controlled_observation(measured, confidence)):
                    result = core.process_projected(image, 5, 0., **arguments)
                region = result.regions[0]
                np.testing.assert_array_equal(region.protection_alpha, region.raw_protection_alpha)
                self.assertFalse(result.diagnostics['parents']['center_midline']['observation_used'])

    def test_evidence_configuration_does_not_change_ordered_calls(self):
        image, arguments = image_and_priors()
        observed = controlled_observation(LineGeometry([182., 20.], [196., 160.], 6., 6.), .35)
        with self.core() as baseline, self.core(independent_correction_mode='evidence') as evidence, patch(
                'white_line.full_line.observe_full_line', return_value=observed):
            for frame_id in (0, 1):
                call = dict(arguments, processing_mode='ordered')
                expected = baseline.process_projected(image, frame_id, 40. * frame_id, **call)
                actual = evidence.process_projected(image, frame_id, 40. * frame_id, **call)
                self.assertEqual(result_fingerprint(actual), result_fingerprint(expected))
                self.assertEqual(actual.diagnostics['history_used'], expected.diagnostics['history_used'])

    def test_process_worker_uses_full_evidence_with_zero_legacy_cap(self):
        image, arguments = image_and_priors(x=165.)
        options = dict(independent_correction_px=0., independent_correction_mode='evidence')
        with self.core(**options) as direct, self.core(independent_workers=1, **options) as worker:
            expected = direct.process_projected(image, 4, 0., **arguments)
            actual = worker.process_projected(image, 4, 0., **arguments)
        self.assertEqual(result_fingerprint(actual), result_fingerprint(expected))
        self.assertEqual(actual.diagnostics['independent_correction_mode'], 'evidence')
        self.assertGreater(actual.diagnostics['parents']['center_midline']['applied_correction_bound_px'], 3.)

    def test_invalid_bound_parameters_are_explicit_errors(self):
        with self.assertRaises(ValueError):
            self.core(independent_correction_mode='invalid')
        for value in (-1., np.nan, np.inf, True, np.bool_(False)):
            with self.subTest(cap=value), self.assertRaises(ValueError):
                self.core(independent_correction_px=value)
        for value in (0., -1., np.nan, np.inf, True, np.bool_(False)):
            with self.subTest(ratio=value), self.assertRaises(ValueError):
                self.core(independent_correction_width_ratio=value)


if __name__ == '__main__':
    unittest.main()
