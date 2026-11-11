import hashlib
import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from white_line.full_line import FullLineSegmenter
from white_line.baselines.full_line_v1.full_line import FullLineSegmenter as Frozen


class FullLineBaselineTests(unittest.TestCase):
    def test_frozen_package_bytes(self):
        root = Path(__file__).resolve().parents[2]/'white_line/baselines/full_line_v1'
        record = json.loads((root/'SNAPSHOT.json').read_text())
        self.assertEqual(record['source_commit'], '8df93638044c6b069874124288d1bf72f0377100')
        self.assertEqual(len(record['files']), 22)
        for name, digest in record['files'].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(), digest, name)

    def test_shared_preparation_keeps_lsd_ema_alpha_exact(self):
        # Explicit expanded profile retains the historical implementation;
        # the current default intentionally has strict geometric support.
        baseline, candidate = Frozen(estimate_motion=False), FullLineSegmenter(estimate_motion=False,
            protection_policy='expanded', margin_px=.75, feather_px=1., end_margin_px=1.,
            independent_correction_px=None)
        frame = np.full((240, 320, 3), (30, 90, 25), np.uint8)
        cv2.line(frame, (160, 20), (160, 220), (225, 230, 225), 4)
        occlusion = np.zeros(frame.shape[:2], np.uint8)
        occlusion[100:110, 155:166] = 255
        for index in range(4):
            priors = {'center_midline': {'endpoints': [[159+index*.1, 40.], [159+index*.1, 200.]], 'widths': [4., 4.]}}
            options = dict(priors=priors, motion_h=np.eye(3), occlusion_mask=occlusion)
            expected = baseline.process_projected(frame, index, index*33., **options)
            actual = candidate.process_projected(frame, index, index*33., **options)
            np.testing.assert_array_equal(actual.compose_protection_alpha(), expected.compose_protection_alpha())
            for a, b in zip(actual.regions, expected.regions):
                self.assertEqual(a.bbox, b.bbox)
                if a.geometry is not None:
                    self.assertEqual(a.geometry.to_dict(), b.geometry.to_dict())


if __name__ == '__main__':
    unittest.main()
