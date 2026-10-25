"""Protect source provenance and ensure compatibility does not change the baseline."""

import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.baseline import BaselineDetector, normalize_segments
from white_line.legacy.lsd import WhiteLineDetector

ROOT = Path(__file__).resolve().parents[1]


def read_image(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        manifest = json.loads((ROOT / 'data/manifest.json').read_text(encoding='utf-8'))
        cls.samples = manifest['samples']

    def test_original_attachments_and_samples_are_unchanged(self):
        provenance = json.loads((ROOT / 'docs/provenance.json').read_text(encoding='utf-8'))
        for item in provenance['artifacts'] + self.samples:
            path = ROOT / item.get('path', item.get('image'))
            with self.subTest(path=path):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item['sha256'])

    def test_both_opencv_segment_shapes_and_empty_output(self):
        lines = np.arange(12, dtype=np.float32).reshape(3, 4)
        for value in (lines, lines[:, None, :]):
            np.testing.assert_array_equal(normalize_segments(value), lines)
        for value in (None, np.empty((0, 1, 4))):
            self.assertEqual(normalize_segments(value).shape, (0, 4))
        with self.assertRaises(ValueError):
            normalize_segments(np.zeros((2, 2, 2)))

    def test_all_samples_match_original_with_only_opencv_shape_shims(self):
        # Run the untouched source with old-format OpenCV outputs as an oracle.
        # This guards against changing thresholds, fallback logic or mask semantics
        # while accommodating OpenCV 5's flatter arrays.
        original = WhiteLineDetector()
        native_lsd = original.line_segment_detector
        native_hough = cv2.HoughLinesP

        class OldShapeLSD:
            def detect(self, image):
                result = list(native_lsd.detect(image))
                if result[0] is not None:
                    result[0] = result[0].reshape(-1, 1, 4)
                return tuple(result)

        def old_shape_hough(*args, **kwargs):
            result = native_hough(*args, **kwargs)
            return None if result is None else result.reshape(-1, 1, 4)

        original.line_segment_detector = OldShapeLSD()
        adapted = BaselineDetector()
        for sample in self.samples:
            with self.subTest(sample=sample['id']):
                image = read_image(ROOT / sample['image'])
                untouched = image.copy()
                with patch.object(cv2, 'HoughLinesP', side_effect=old_shape_hough):
                    expected = original.detect(image)
                actual = adapted.detect(image)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(image, untouched)
                self.assertEqual(actual.shape, (sample['height'], sample['width']))
                self.assertEqual(actual.dtype, np.uint8)
                self.assertTrue(set(np.unique(actual)).issubset({0, 255}))
                np.testing.assert_array_equal(adapted.detect(image), actual)

    def test_profile_preserves_output_and_restores_methods_after_failure(self):
        detector = BaselineDetector()
        image = read_image(ROOT / self.samples[0]['image'])
        expected = detector.detect(image)
        actual, stages = detector.profile(image)
        np.testing.assert_array_equal(expected, actual)
        self.assertGreater(stages['lsd_and_filter']['calls'], 0)
        for stage in stages.values():
            self.assertGreaterEqual(stage['ms'], 0)
        with self.assertRaises(ValueError):
            detector.profile(None)
        np.testing.assert_array_equal(detector.detect(image), expected)
        self.assertNotIn('_best_line', detector._detector.__dict__)

    def test_invalid_input_is_rejected_and_blank_frame_is_empty(self):
        detector = BaselineDetector()
        for value in (None, [], np.zeros((10, 10), np.uint8),
                      np.zeros((0, 10, 3), np.uint8), np.zeros((10, 10, 3), np.float32)):
            with self.subTest(value_type=type(value)):
                with self.assertRaises(ValueError):
                    detector.detect(value)
        self.assertFalse(detector.detect(np.zeros((128, 128, 3), np.uint8)).any())


if __name__ == '__main__':
    unittest.main()
