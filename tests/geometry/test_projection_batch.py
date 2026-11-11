"""Per-line frozen widths must preserve the former independent projections."""
import unittest

import numpy as np

from white_line.full_line import _projection, DEFAULT_PARENT_SEGMENTS
from white_line.projected_regions import (
    REGION_IDS, project_regions, project_regions_from_camera,
    _project_regions_with_widths,
)


class ProjectionBatchTests(unittest.TestCase):
    def assert_regions_equal(self, actual, expected):
        for a, b in zip(actual, expected):
            self.assertEqual(a.region_id, b.region_id)
            self.assertEqual(a.status, b.status)
            self.assertEqual(a.bbox, b.bbox)
            self.assertEqual(a.diagnostics, b.diagnostics)
            for key in ('endpoints', 'widths'):
                if getattr(b, key) is None:
                    self.assertIsNone(getattr(a, key))
                else:
                    np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    def test_distinct_widths_horizon_offscreen_and_inplace_changes(self):
        widths = dict(zip(REGION_IDS, (.071, .129, .18)))
        segments = DEFAULT_PARENT_SEGMENTS.copy()
        matrices = [np.array([[7., .2, 500.], [.1, 6., 270.], [.001, .002, 1.]]),
                    np.array([[7., .2, -1000.], [.1, 6., 270.], [0., 0., 1.]]),
                    np.array([[7., .2, 500.], [.1, 6., 270.], [.001, 1., 0.]])]
        for matrix in matrices:
            for changed in (False, True):
                if changed:
                    matrix[0, 2] += .375
                    widths[REGION_IDS[1]] += .005
                    segments[0, :, 0] += .125
                expected = [project_regions((540, 960), matrix, segments=segments,
                    physical_line_width=widths[key], padding=(9, 13))[i]
                    for i, key in enumerate(REGION_IDS)]
                self.assert_regions_equal(_projection((540, 960), matrix, segments,
                    widths, (9, 13)), expected)

    def test_camera_depth_checks_use_each_identity_width(self):
        widths = dict(zip(REGION_IDS, (.08, .16, .4)))
        segments = np.array([[[0., -1.], [0., 1.]],
                             [[.1, -1.], [.1, 1.]],
                             [[1., -1.], [1., 1.]]])
        intrinsic = np.array([[100., 0., 100.], [0., 100., 100.], [0., 0., 1.]])
        camera = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.], [1., 0., 1., .1]])
        for depth in (.1, .03, -2.):
            camera[2, 3] = depth
            expected = [project_regions_from_camera((200, 200), intrinsic, camera,
                segments=segments, physical_line_width=widths[key], padding=(2, 3))[i]
                for i, key in enumerate(REGION_IDS)]
            self.assert_regions_equal(_projection((200, 200), None, segments, widths,
                (2, 3), K=intrinsic, w2c=camera), expected)

    def test_public_scalar_and_internal_width_validation(self):
        for value in ([.1, .2, .3], float('nan'), 0.):
            with self.assertRaises(ValueError):
                project_regions((100, 100), np.eye(3), physical_line_width=value)
        for widths in ([.1, .2], [.1, 0., .3], [.1, np.inf, .3]):
            with self.assertRaises(ValueError):
                _project_regions_with_widths((100, 100), np.eye(3), physical_line_widths=widths)


if __name__ == '__main__':
    unittest.main()
