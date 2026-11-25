"""Contracts for calibration-driven ROI identity, extent and coordinate safety."""

import unittest

import numpy as np

from white_line.integration import DEFAULT_FIELD_SEGMENTS
from white_line.protection_core import regions_from_priors
from white_line.projected_regions import (
    REGION_IDS, camera_plane_homography, project_regions,
    project_regions_from_camera, target_extent_mask, world_to_image_from_camera,
)


def affine(scale=5., x=250.25, y=100.75):
    return np.array([[scale, 0., x], [0., scale, y], [0., 0., 1.]])


def three_same(points):
    return np.repeat(np.asarray(points, np.float64)[None], 3, axis=0)


class ProjectedRegionTests(unittest.TestCase):
    def test_three_identities_and_subpixel_global_endpoints(self):
        h = affine()
        regions = project_regions((240, 500, 3), h)
        self.assertEqual(tuple(r.region_id for r in regions), REGION_IDS)
        self.assertEqual([r.status for r in regions], ["ok"] * 3)
        for region, world in zip(regions, DEFAULT_FIELD_SEGMENTS):
            expected = np.asarray(world)[:, :2] * 5. + [250.25, 100.75]
            np.testing.assert_allclose(region.endpoints, expected, atol=1e-12)
            np.testing.assert_allclose(region.widths, [.6, .6], atol=1e-12)
            np.testing.assert_array_equal(region.original_endpoints, region.endpoints)
            x0, y0, x1, y1 = region.bbox
            self.assertTrue(0 <= x0 < x1 <= 500)
            self.assertTrue(0 <= y0 < y1 <= 240)
            self.assertEqual(target_extent_mask(region).shape, (y1 - y0, x1 - x0))
        self.assertEqual(regions[0].bbox, (199, 0, 301, 217))

    def test_missing_regions_keep_identity_and_padding_is_not_target(self):
        regions = project_regions((240, 500), affine(x=40.25), padding=(400, 400))
        self.assertEqual(tuple(r.region_id for r in regions), REGION_IDS)
        self.assertEqual([r.status for r in regions], ["ok", "out_of_frame", "ok"])
        self.assertIsNone(regions[1].bbox)
        self.assertIsNone(target_extent_mask(regions[1]))
        self.assertIsNotNone(regions[1].endpoints)
        later = project_regions((240, 500), affine(x=460.25))
        self.assertEqual([r.status for r in later], ["ok", "ok", "out_of_frame"])
        self.assertEqual(later[1].region_id, "left_penalty_front")

    def test_context_crop_does_not_extend_target_or_hard_clip_normal_width(self):
        region = project_regions((240, 500), affine(), padding=(25, 30))[0]
        mask = target_extent_mask(region, end_margin_px=0.)
        x0, y0, x1, y1 = region.bbox
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(set(np.unique(mask)), {0, 255})
        # At the segment midpoint every normal-direction pixel is eligible,
        # including grass dozens of pixels away from the .6 px paint width.
        self.assertTrue(np.all(mask[101 - y0] == 255))
        self.assertTrue(np.all(mask[0] == 0))
        self.assertTrue(np.all(mask[-1] == 0))
        rows = np.flatnonzero(mask[:, 0]) + y0
        self.assertGreaterEqual(rows.min(), region.endpoints[:, 1].min())
        self.assertLessEqual(rows.max(), region.endpoints[:, 1].max())
        wider_margin = target_extent_mask(region, end_margin_px=5.)
        self.assertGreater(np.count_nonzero(wider_margin), np.count_nonzero(mask))
        # ROI translation preserves the expected full-frame endpoint extent.
        self.assertTrue(np.all(mask[:, 0] == mask[:, -1]))
        self.assertGreater(x1 - x0, 40)

    def test_partially_visible_segments_preserve_original_length(self):
        points = [[10., -5000., 0.], [10., 5000., 0.]]
        region = project_regions((100, 120), np.eye(3), padding=(3, 4),
                                 segments=three_same(points))[0]
        self.assertEqual(region.status, "ok")
        np.testing.assert_array_equal(region.endpoints, np.asarray(points)[:, :2])
        self.assertEqual(region.bbox, (6, 0, 14, 100))
        visible = np.asarray(region.diagnostics["visible_endpoints"])
        self.assertGreater(visible[0, 1], -1.)
        self.assertLess(visible[1, 1], 101.)
        self.assertTrue(region.diagnostics["partially_visible"])
        self.assertTrue(np.all(target_extent_mask(region) == 255))

    def test_diagonal_segment_outside_corner_is_not_a_visible_bbox(self):
        points = [[-100., 20.], [20., -100.]]
        regions = project_regions((100, 120), np.eye(3), padding=(100, 100),
                                  segments=three_same(points))
        self.assertEqual([r.status for r in regions], ["out_of_frame"] * 3)

    def test_world_and_pixel_visibility_use_finite_paint_without_context_padding(self):
        cases = [
            ([[-20., 35.], [-.25, 35.]], "out_of_frame"),  # beyond a flat end
            ([[-.5, -.5], [-12., -12.]], "out_of_frame"),  # cap misses a corner
            ([[-20., 35.], [125., 35.]], "ok"),           # both ends offscreen
            ([[10., -1.], [45., -1.]], "ok"),             # only the paint enters
        ]
        for points, expected in cases:
            with self.subTest(points=points):
                targets = {key: dict(endpoints=points, widths=[4., 4.]) for key in REGION_IDS}
                for regions in (
                    project_regions((70, 100), np.eye(3), segments=three_same(points),
                                    physical_line_width=4., padding=(50, 50)),
                    regions_from_priors((70, 100), targets, padding=(50, 50)),
                ):
                    self.assertEqual([r.status for r in regions], [expected] * 3)
                    self.assertTrue(all((r.bbox is None) == (expected == "out_of_frame")
                                        for r in regions))

    def test_tapered_paint_at_image_edge_uses_local_width(self):
        points = [[-200., -5.], [10., -5.]]
        for widths, expected in (([40., .2], "out_of_frame"), ([.2, 40.], "ok")):
            for ends, ends_widths in ((points, widths), (points[::-1], widths[::-1])):
                region = regions_from_priors((70, 100), {REGION_IDS[0]:
                    dict(endpoints=ends, widths=ends_widths)}, padding=(50, 50))[0]
                self.assertEqual(region.status, expected)

    def test_line_paint_can_enter_frame_when_center_is_just_outside(self):
        points = [[-.02, 10.], [-.02, 70.]]
        region = project_regions((100, 120), np.eye(3), padding=(0, 0),
                                 segments=three_same(points))[0]
        self.assertEqual(region.status, "ok")
        self.assertEqual(region.bbox, (0, 10, 1, 70))

    def test_homography_scale_and_sign_do_not_change_projection(self):
        original = project_regions((240, 500), affine())
        for scale in (1e-120, 1e120, -1., -37.):
            with self.subTest(scale=scale):
                scaled = project_regions((240, 500), affine() * scale)
                for reference, actual in zip(original, scaled):
                    self.assertEqual(actual.bbox, reference.bbox)
                    np.testing.assert_allclose(actual.endpoints, reference.endpoints, atol=1e-12)
                    np.testing.assert_allclose(actual.widths, reference.widths, atol=1e-12)

    def test_horizon_crossing_or_touching_is_individually_invalid(self):
        h = np.array([[10., 0., 50.], [0., 10., 50.], [0., 1., 0.]])
        points = np.asarray([
            [[0., -1.], [0., 1.]],
            [[1., 0.], [1., 3.]],
            [[2., 1.], [2., 3.]],
        ])
        regions = project_regions((200, 200), h, segments=points)
        self.assertEqual([r.status for r in regions],
                         ["invalid_projection", "invalid_projection", "ok"])
        self.assertIn("horizon", regions[0].diagnostics["reason"])

    def test_invalid_segment_does_not_remove_other_identities(self):
        points = np.asarray(DEFAULT_FIELD_SEGMENTS, dtype=np.float64)
        points[1, 0, 0] = np.nan
        regions = project_regions((240, 500), affine(), segments=points)
        self.assertEqual([r.status for r in regions], ["ok", "invalid_projection", "ok"])
        self.assertIsNone(regions[1].endpoints)
        points = np.asarray(DEFAULT_FIELD_SEGMENTS, dtype=np.float64)
        points[1, 0, 2] = np.nan
        self.assertEqual(project_regions((240, 500), affine(), segments=points)[1].status,
                         "invalid_projection")

    def test_perspective_width_is_perpendicular_and_changes_along_line(self):
        h = np.array([[10., 0., 100.], [0., 10., 100.], [0., .02, 1.]])
        region = project_regions((240, 500), h)[0]
        self.assertEqual(region.status, "ok")
        self.assertGreater(region.widths[0], region.widths[1])
        # Offset +/- .06 metres in X projects horizontally; the line's image
        # normal is oblique, so Euclidean offset length would overestimate width.
        delta = region.endpoints[1] - region.endpoints[0]
        normal_x = abs(delta[1]) / np.linalg.norm(delta)
        expected = 1.2 / (1. + .02 * np.array([-9.15, 9.15])) * normal_x
        np.testing.assert_allclose(region.widths, expected, rtol=1e-12)

    def test_custom_segments_and_mapping_keep_fixed_identity_order(self):
        segments = np.asarray(DEFAULT_FIELD_SEGMENTS, dtype=np.float64) * .9
        mapped = dict(zip(reversed(REGION_IDS), reversed(segments)))
        first = project_regions((240, 500), affine(), segments=segments)
        second = project_regions((240, 500), affine(), segments=mapped)
        for a, b in zip(first, second):
            self.assertEqual(a.region_id, b.region_id)
            np.testing.assert_array_equal(a.endpoints, b.endpoints)
        with self.assertRaisesRegex(ValueError, "exactly"):
            project_regions((240, 500), affine(), segments={"center_midline": segments[0]})

    def test_camera_homography_and_motion_match_direct_projection(self):
        K = np.array([[800., 0., 320.], [0., 700., 180.], [0., 0., 1.]])
        extrinsic = np.eye(4)
        extrinsic[:3, 3] = [1., 2., 20.]
        previous = world_to_image_from_camera(K, extrinsic)
        changed = extrinsic.copy()
        changed[:3, 3] = [1.5, 2.4, 22.]
        current = world_to_image_from_camera(K, changed[:3])
        motion = camera_plane_homography(previous, current)
        world = np.array([[0., 0., 1.], [1., 2., 1.], [20., -8., 1.]])
        before = world @ previous.T
        transformed = before @ motion.T
        direct = world @ current.T
        np.testing.assert_allclose(transformed[:, :2] / transformed[:, 2:],
                                   direct[:, :2] / direct[:, 2:], atol=1e-12)
        plane = K @ extrinsic[:3, [0, 1, 3]]
        np.testing.assert_allclose(previous / previous[2, 2], plane / plane[2, 2])

    def test_camera_front_depth_matches_homography_and_rejects_behind(self):
        K = np.array([[800., 0., 320.], [0., 700., 180.], [0., 0., 1.]])
        extrinsic = np.eye(4)
        extrinsic[2, 3] = 100.
        h = world_to_image_from_camera(K, extrinsic)
        direct = project_regions((360, 640), h, padding=(10, 20))
        front = project_regions_from_camera((360, 640), K, extrinsic, padding=(10, 20))
        for expected, actual in zip(direct, front):
            self.assertEqual(actual.status, expected.status)
            self.assertEqual(actual.bbox, expected.bbox)
            np.testing.assert_array_equal(actual.endpoints, expected.endpoints)
            np.testing.assert_array_equal(actual.widths, expected.widths)
            self.assertEqual(actual.diagnostics["camera_depth_min"], 100.)
        extrinsic[2, 3] = -100.
        behind = project_regions_from_camera((360, 640), K, extrinsic)
        self.assertEqual([r.status for r in behind], ["invalid_projection"] * 3)
        self.assertEqual(tuple(r.region_id for r in behind), REGION_IDS)
        for region in behind:
            self.assertIsNone(region.bbox)
            self.assertIsNone(region.endpoints)
            self.assertIsNone(target_extent_mask(region))
            self.assertIn("behind", region.diagnostics["reason"])
        # The sign-ambiguous pure-H API deliberately does not infer depth.
        plane = world_to_image_from_camera(K, extrinsic)
        h_regions = project_regions((360, 640), plane)
        negative_h = project_regions((360, 640), -plane)
        self.assertEqual([r.status for r in h_regions], ["ok"] * 3)
        for a, b in zip(h_regions, negative_h):
            np.testing.assert_array_equal(a.endpoints, b.endpoints)

    def test_camera_depth_threshold_checks_paint_footprint_and_custom_segments(self):
        K = np.eye(3)
        extrinsic = np.eye(4)
        extrinsic[2, 3] = .1
        self.assertEqual([r.status for r in project_regions_from_camera(
            (200, 200), K, extrinsic, min_depth=.2)], ["invalid_projection"] * 3)
        # Both centre endpoints are in front, but the 12 cm paint footprint
        # crosses the camera plane. Reject the target instead of projecting it.
        extrinsic[2, 0] = 1.
        extrinsic[2, 3] = .03
        points = three_same([[0., 1., 0.], [0., 2., 0.]])
        regions = project_regions_from_camera((200, 200), K, extrinsic, segments=points)
        self.assertEqual([r.status for r in regions], ["invalid_projection"] * 3)
        self.assertTrue(all(r.diagnostics["camera_depth_min"] < 0 for r in regions))
        for min_depth in (0, -1, np.nan, np.inf):
            with self.subTest(min_depth=min_depth), self.assertRaises(ValueError):
                project_regions_from_camera((200, 200), K, extrinsic, min_depth=min_depth)

    def test_invalid_calibration_and_configuration_are_rejected(self):
        for matrix in (np.zeros((3, 3)), np.diag([1., 1., 0.]),
                       np.full((3, 3), np.nan), np.eye(4)):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                project_regions((240, 500), matrix)
        for shape in ((0, 10), (10., 20), (True, 20), (10,)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                project_regions(shape, affine())
        for padding in ((-1, 0), (np.inf, 2), (2,), (2, 3, 4)):
            with self.subTest(padding=padding), self.assertRaises(ValueError):
                project_regions((240, 500), affine(), padding=padding)
        for line_width in (0, -1, np.nan, np.inf):
            with self.subTest(line_width=line_width), self.assertRaises(ValueError):
                project_regions((240, 500), affine(), physical_line_width=line_width)
        with self.assertRaises(ValueError):
            project_regions((240, 500), affine(), segments=np.ones((3, 2, 3)))
        with self.assertRaises(ValueError):
            world_to_image_from_camera(np.eye(3), np.eye(3))
        with self.assertRaises(ValueError):
            camera_plane_homography(np.eye(3), np.zeros((3, 3)))
        region = project_regions((240, 500), affine())[0]
        for margin in (-1, np.nan, np.inf):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                target_extent_mask(region, end_margin_px=margin)


if __name__ == "__main__":
    unittest.main()
