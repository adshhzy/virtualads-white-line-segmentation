"""Per-call geometry reuse preserves the frozen post-fit byte patterns."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from tests.fixtures import full_line_geometry_bffc10c as frozen
from tests.integration.test_full_line import frame, observation, priors
from white_line.full_line import FullLineSegmenter, _rigid_correction
from white_line.observations import LineGeometry
from white_line.protection import protection_alpha, regions_from_priors


class PostfitGeometryCacheTests(unittest.TestCase):
    def test_clipped_bounds_match_all_four_corners_including_half_pixel_edges(self):
        from white_line.projected_regions import _pixel_bbox
        rng = np.random.default_rng(151668)
        segments = [np.array([[0., 7.5], [100., 7.5]]), np.array([[79.5, 100.], [79.5, -15.]]),
                    np.array([[400., 500.], [700., 800.]])]
        segments.extend(rng.uniform(-1000, 1000, (100, 2, 2)))
        for points in segments:
            direction = (points[1] - points[0]) / np.linalg.norm(points[1] - points[0])
            normal = np.array([-direction[1], direction[0]])
            for radius, extension in ((.5, 0.), (3.5, 2.), (33., 4.2)):
                corners = np.concatenate([points + s * radius * normal + t * extension * direction
                    for s in (-1, 1) for t in (-1, 1)])
                expected = (*np.clip(np.floor(corners.min(0)), 0, (80, 100)),
                            *np.clip(np.ceil(corners.max(0) + 1), 0, (80, 100)))
                dx, dy = abs(direction)
                self.assertEqual(_pixel_bbox(points, 80, 100, radius*dy, radius*dx,
                                             extension*dx, extension*dy), expected)

    def test_roi_translation_preserves_projected_width_rounding(self):
        rng = np.random.default_rng(151659)
        for j in range(100):
            points = rng.uniform(-3000, 4000, (2, 2))
            geom = LineGeometry(*points, .25 if j % 2 else 1., 7.5)
            dx, dy = rng.integers(-1920, 1920, 2)
            matrix = np.array([[1., 0., dx], [0., 1., dy], [0., 0., 1.]])
            self.assert_geometry_exact(geom.transformed(matrix), geom.translated(dx, dy))

    def assert_geometry_exact(self, before, after):
        self.assertEqual(before.p0.tobytes(), after.p0.tobytes())
        self.assertEqual(before.p1.tobytes(), after.p1.tobytes())
        self.assertEqual(np.asarray([before.width0, before.width1]).tobytes(),
                         np.asarray([after.width0, after.width1]).tobytes())

    def test_rigid_correction_matches_frozen_bytes_for_reversed_and_sloped_lines(self):
        rng = np.random.default_rng(3422)
        original_norm = np.linalg.norm
        for index in range(20):
            p0 = rng.uniform(-20., 20., 2)
            delta = rng.uniform(20., 80., 2)
            if index % 4 == 0:
                delta[0] = 0.
            angle = rng.uniform(-.08, .08)
            rotation = np.array([[math.cos(angle), -math.sin(angle)],
                                 [math.sin(angle), math.cos(angle)]])
            prior = LineGeometry(p0, p0+delta, 4., 5.)
            endpoints = np.stack((p0, p0+delta)) @ rotation.T + rng.uniform(-4., 4., 2)
            if index % 2:
                endpoints = endpoints[::-1]
            stable = LineGeometry(*endpoints, 4., 5.)
            reference = p0 + .3*delta
            with patch('white_line.full_line.np.linalg.norm', wraps=original_norm) as old_count:
                expected = frozen.rigid_correction(prior, stable, reference)
            with patch('white_line.full_line.np.linalg.norm', wraps=original_norm) as new_count:
                actual = _rigid_correction(prior, stable, reference)
            self.assertEqual(expected.tobytes(), actual.tobytes())
            self.assertLess(new_count.call_count, old_count.call_count)

    def test_ema_cache_preserves_reliable_missing_history_and_rejected_paths(self):
        prior = LineGeometry([160., 30.], [162., 210.], 4., 5.)
        old = LineGeometry(prior.p0+[2., 0.], prior.p1+[2., 0.], 4., 5.)
        with FullLineSegmenter(estimate_motion=False) as core:
            for observed in (None, observation(prior, dx=4.), observation(prior, dx=80.),
                             observation(prior, dx=4., confidence=.1)):
                for previous, motion in ((None, None), (old, np.eye(3)),
                                         (old, np.array([[1., 0., 100.], [0., 1., 0.], [0., 0., 1.]]))):
                    expected, expected_detail = frozen.track_ema(core, prior, observed, previous,
                                                                motion, 33., frame().shape, 50.)
                    actual, actual_detail = core._track(prior, observed, previous, motion,
                                                        33., frame().shape, 50.)
                    self.assert_geometry_exact(expected, actual)
                    self.assertEqual(expected_detail, actual_detail)

    def test_corner_bbox_and_both_alpha_planes_match_frozen_formulas(self):
        child_priors = priors()
        parent_priors = priors(y0=30., y1=210.)
        image = frame()
        for offset in (-5., 0., 5.):
            # This fixture proves byte compatibility of the historical profile.
            # The default strict/bounded profile is tested separately.
            with FullLineSegmenter(estimate_motion=False, processing_mode='independent',
                    protection_policy='expanded', margin_px=.75, feather_px=1., end_margin_px=1.,
                    independent_correction_px=None) as core:
                parent = LineGeometry([160., 30.], [160., 210.], 4., 4.)
                observed = observation(parent, dx=offset)
                with patch('white_line.full_line.observe_full_line', return_value=observed):
                    result = core.process_projected(image, 0, 0., priors=child_priors,
                                                    parent_priors=parent_priors)
                stable, _ = frozen.track_ema(core, parent, observed, None, None, 0., image.shape)
                correction = frozen.rigid_correction(parent, stable, stable.midpoint)
                raw = LineGeometry([160., 90.], [160., 150.], 4., 4.)
                endpoints = np.stack((raw.p0, raw.p1))
                corrected = (np.c_[endpoints, np.ones(2)] @ correction.T)[:, :2]
                geometry = LineGeometry(*corrected, 4., 4.)
                padding = math.ceil(core.max_offset_px+core.margin_px+core.feather_px+core.end_margin_px+2)
                child = regions_from_priors(image.shape, child_priors, padding=(padding, padding))[0]
                corners = frozen.corners(corrected, geometry,
                    .5*4.+core.margin_px+core.feather_px, core.end_margin_px+core.feather_px)
                low = np.clip(np.minimum(child.bbox[:2], np.floor(corners.min(0))),
                              [0, 0], [image.shape[1], image.shape[0]]).astype(int)
                high = np.clip(np.maximum(child.bbox[2:], np.ceil(corners.max(0)+1)),
                               [0, 0], [image.shape[1], image.shape[0]]).astype(int)
                bbox = tuple(map(int, (*low, *high)))
                region = result.regions[0]
                self.assertEqual(region.bbox, bbox)
                self.assert_geometry_exact(geometry, region.protection_geometry)
                x0, y0, x1, y1 = bbox
                options = dict(margin_px=core.margin_px, feather_px=core.feather_px,
                               end_margin_px=core.end_margin_px)
                expected = protection_alpha((y1-y0, x1-x0), geometry.translated(-x0, -y0), **options)
                expected_raw = protection_alpha((y1-y0, x1-x0), raw.translated(-x0, -y0), **options)
                self.assertEqual(expected.tobytes(), region.protection_alpha.tobytes())
                self.assertEqual(expected_raw.tobytes(), region.raw_protection_alpha.tobytes())


if __name__ == '__main__':
    unittest.main()
