import copy
import unittest
from unittest.mock import patch

import numpy as np

from white_line.block_lsd import BlockLineObservation
from white_line.full_line import FullLineSegmenter
from white_line.geometry_filter import adaptive_track, predict_covariance
from white_line.observations import LineGeometry


SHAPE = (120, 240, 3)
LINE = LineGeometry([20., 60.], [220., 60.], 4., 4.)


def observation(offset=0., variance=.04):
    geometry = LINE.translated(0., offset)
    diagnostics = {'uncertainty': {'available': True,
        'visible_anchors': [LINE.p0.tolist(), LINE.p1.tolist()],
        'anchor_covariance_px2': (np.eye(2)*variance).tolist()}}
    return BlockLineObservation(geometry, .8, .9, .1, np.empty((0, 2)), np.empty(0), [], diagnostics)


class GeometryFilterTests(unittest.TestCase):
    def test_motion_prediction_transports_covariance_under_zoom(self):
        matrix = np.array([[1.5, 0., 3.], [0., 1.5, -2.], [0., 0., 1.]])
        moved = LINE.transformed(matrix)
        covariance = np.array([[.3, .1], [.1, .4]])
        result = predict_covariance(LINE, covariance, matrix,
            np.stack((moved.p0, moved.p1)), moved.normal)
        np.testing.assert_allclose(result, covariance*1.5**2, atol=1e-7)

    def test_low_quality_measurements_have_less_influence(self):
        low_noise, a = adaptive_track(LINE, observation(.5, .01), LINE, np.eye(3), 33., SHAPE,
                                      old_covariance=np.eye(2)*.1, observation_age_ms=33.)
        high_noise, b = adaptive_track(LINE, observation(.5, 4.), LINE, np.eye(3), 33., SHAPE,
                                      old_covariance=np.eye(2)*.1, observation_age_ms=33.)
        self.assertTrue(a['observation_used'] and b['observation_used'])
        self.assertGreater(low_noise.midpoint[1], high_noise.midpoint[1]+.2)
        self.assertLess(low_noise.midpoint[1], 60.5)

    def test_covariance_uses_saved_prior_axis_after_direction_correction(self):
        tilted = LineGeometry([20., 58.], [220., 62.], 4., 4.)
        covariance = np.array([[.4, .1], [.1, .7]])
        result = predict_covariance(tilted, covariance, np.eye(3),
            np.stack((LINE.p0, LINE.p1)), LINE.normal, old_normal=LINE.normal)
        np.testing.assert_allclose(result, covariance, atol=1e-8)

    def test_inconsistent_innovation_is_held_then_falls_back(self):
        old = LINE.translated(0., 2.)
        result, detail = adaptive_track(LINE, observation(12.), old, np.eye(3), 33., SHAPE,
            old_covariance=np.eye(2)*.02, observation_age_ms=100.)
        self.assertFalse(detail['observation_used'])
        self.assertTrue(detail['holding_missing_observation'])
        np.testing.assert_allclose(result.p0, old.p0)
        expired, detail = adaptive_track(LINE, None, old, np.eye(3), 33., SHAPE,
            old_covariance=np.eye(2)*.02, observation_age_ms=300.)
        self.assertEqual(detail['tracking_state'], 'projection_fallback')
        self.assertGreater(expired.p0[1], LINE.p0[1])
        self.assertLess(expired.p0[1], old.p0[1])

    def test_variances_remain_positive_and_input_covariance_owned(self):
        covariance = np.array([[.2, .1], [.1, .2]])
        before = covariance.copy()
        _, detail = adaptive_track(LINE, observation(.2), LINE, np.eye(3), 40., SHAPE,
                                    old_covariance=covariance, observation_age_ms=40.)
        np.testing.assert_array_equal(covariance, before)
        self.assertTrue(np.all(np.linalg.eigvalsh(detail['anchor_covariance_px2']) > 0))

    def test_current_projection_width_never_depends_on_measurement_width(self):
        measured = observation(.5)
        measured.geometry = LineGeometry(measured.geometry.p0, measured.geometry.p1, 40., 50.)
        result, _ = adaptive_track(LINE, measured, None, None, 0., SHAPE)
        self.assertEqual((result.width0, result.width1), (4., 4.))

    def test_adaptive_core_resets_covariance_and_preserves_frozen_profile(self):
        core = FullLineSegmenter(tracking_mode='adaptive', estimate_motion=False)
        profile = core.freeze_widths(.12)
        image = np.zeros(SHAPE, np.uint8)
        priors = {'center_midline': {'endpoints': [LINE.p0.tolist(), LINE.p1.tolist()], 'widths': [4., 4.]}}
        with patch('white_line.full_line.observe_full_line', return_value=observation(.5)):
            first = core.process_projected(image, 0, 0., priors=priors)
            expected = copy.deepcopy(core._covariances)
            first.diagnostics['parents']['center_midline']['anchor_covariance_px2'][0][0] = 9999.
            np.testing.assert_array_equal(core._covariances['center_midline'], expected['center_midline'])
            core.reset_tracking()
            self.assertEqual(core._covariances, {})
            self.assertEqual(core.width_profile, profile)

    def test_invalid_mask_does_not_commit_motion_or_covariance(self):
        core = FullLineSegmenter(tracking_mode='adaptive')
        image = np.zeros(SHAPE, np.uint8)
        bad = np.zeros(SHAPE[:2]); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            core.process_projected(image, 0, 0., priors={}, occlusion_mask=bad)
        self.assertIsNone(core._frame_id)
        self.assertEqual(core._covariances, {})


if __name__ == '__main__':
    unittest.main()
