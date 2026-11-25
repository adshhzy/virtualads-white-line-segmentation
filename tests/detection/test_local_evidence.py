import unittest
import json
from pathlib import Path
import cv2
import numpy as np

from white_line.local_evidence import LocalLineObserver
from experiments.legacy.observations import (LineGeometry, render_band, clip_geometry,
                                     blend_geometry, geometry_from_mask)


def reference_visible_mask(observer, image_bgr, geometry, occlusion_mask=None):
    """Frozen pre-optimization visibility implementation: exact pixel oracle."""
    band = render_band(image_bgr.shape, geometry)
    if geometry is None or not np.any(band):
        return band
    if occlusion_mask is not None and occlusion_mask.shape != band.shape:
        raise ValueError('Occlusion mask shape must match image')
    h, w = band.shape
    ys, xs = np.nonzero(band)
    points = np.column_stack([xs, ys]).astype(np.float32)
    offset = np.clip(geometry.widths_at(points) * .85 + 3, 4, 64)
    normal = geometry.normal
    left, right = points - offset[:, None] * normal, points + offset[:, None] * normal
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    def sample(q):
        return cv2.remap(gray, q[:, 0].astype(np.float32).reshape(-1, 1),
                         q[:, 1].astype(np.float32).reshape(-1, 1),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1)
    left_values, right_values = [], []
    for start in range(0, len(points), 16000):
        left_values.append(sample(left[start:start + 16000]))
        right_values.append(sample(right[start:start + 16000]))
    background = .5 * (np.concatenate(left_values).astype(np.float32) + np.concatenate(right_values))
    supported = gray[ys, xs].astype(np.float32) - background > observer.min_contrast * .6
    side_valid = ((left[:, 0] >= 0) & (left[:, 0] < w) & (left[:, 1] >= 0) & (left[:, 1] < h)
                  & (right[:, 0] >= 0) & (right[:, 0] < w) & (right[:, 1] >= 0) & (right[:, 1] < h))
    result = np.zeros_like(band)
    result[ys[supported & side_valid], xs[supported & side_valid]] = 255
    if occlusion_mask is not None:
        result[occlusion_mask > 0] = 0
    return result


class LocalEvidenceTests(unittest.TestCase):
    def test_shifted_line_on_brown_ground_without_green_gate(self):
        image = np.full((180, 140, 3), (62, 88, 120), np.uint8)
        truth = LineGeometry([65, 0], [77, 179], 6, 10)
        image[render_band(image.shape, truth) > 0] = (210, 215, 215)
        prior = truth.translated(-4, 0)
        observation = LocalLineObserver().measure(image, prior)
        self.assertIsNotNone(observation.geometry)
        self.assertGreater(observation.confidence, .6)
        self.assertLess(abs((observation.geometry.midpoint - truth.midpoint) @ truth.normal), 1)
        self.assertGreater(observation.geometry.width1, observation.geometry.width0 + 2)

    def test_occlusion_is_excluded_from_current_visible_output(self):
        image = np.full((180, 140, 3), (55, 115, 55), np.uint8)
        truth = LineGeometry([68, 0], [68, 179], 7, 7)
        image[render_band(image.shape, truth) > 0] = 225
        occlusion = np.zeros(image.shape[:2], np.uint8)
        occlusion[60:105, 50:90] = 255
        image[occlusion > 0] = 245  # A white shirt must not become line evidence.
        observer = LocalLineObserver()
        observation = observer.measure(image, truth, occlusion_mask=occlusion)
        self.assertIsNotNone(observation.geometry)
        visible = observer.visible_mask(image, observation.geometry, occlusion)
        self.assertFalse(visible[occlusion > 0].any())
        self.assertGreater(np.count_nonzero(visible[:50]), 200)

    def test_uniform_bright_ground_has_no_local_line_evidence(self):
        image = np.full((180, 140, 3), 220, np.uint8)
        observation = LocalLineObserver().measure(image, LineGeometry([70, 0], [70, 179], 8, 8))
        self.assertIsNone(observation.geometry)

    def test_thin_line_survives_wide_uncertainty_search(self):
        image = np.full((180, 140, 3), (60, 105, 70), np.uint8)
        image[:, 70:72] = 220
        prior = LineGeometry([69, 0], [69, 179], 2, 2)
        observation = LocalLineObserver().measure(image, prior, search_radius=45)
        self.assertIsNotNone(observation.geometry)
        self.assertLess(abs(observation.geometry.midpoint[0] - 70.5), .6)

    def test_wide_band_is_not_end_capped_at_image_side(self):
        line = LineGeometry([0, 80], [20, 0], 20, 20)
        mask = render_band((100, 100), line)
        self.assertEqual(mask[90, 0], 255)

    def test_projected_geometry_scales_width_and_aligns_direction(self):
        line = LineGeometry([40, 0], [50, 100], 4, 8)
        H = np.array([[1.2, 0, 10], [0, 1.2, -2], [0, 0, 1.]])
        moved = line.transformed(H)
        np.testing.assert_allclose(moved.p0, [58, -2])
        self.assertAlmostEqual(moved.width0, 4.8)
        reversed_line = LineGeometry(moved.p1, moved.p0, moved.width1, moved.width0)
        blended = blend_geometry(moved, reversed_line, .5)
        np.testing.assert_allclose(blended.p0, moved.p0)
        self.assertAlmostEqual(blended.width0, moved.width0)

    def test_clip_and_mask_geometry_roundtrip(self):
        line = LineGeometry([20, 10], [21, 110], 5, 5)
        clipped = clip_geometry(line, (150, 100))
        self.assertAlmostEqual(clipped.p0[1], 0)
        self.assertAlmostEqual(clipped.p1[1], 149)
        restored = geometry_from_mask(render_band((150, 100), line))
        self.assertIsNotNone(restored)
        self.assertLess(abs((restored.midpoint - line.p0) @ line.normal), 1)
        self.assertIsNone(clip_geometry(LineGeometry([-10, 0], [-10, 100], 4, 4), (150, 100)))

    def test_optimized_visibility_matches_frozen_path_on_seven_real_rois(self):
        from white_line.fixed import FixedDetector
        root = Path(__file__).resolve().parents[2]
        samples = json.loads((root / 'data/manifest.json').read_text(encoding='utf-8'))['samples']
        observer, detector = LocalLineObserver(), FixedDetector()
        self.assertEqual(len(samples), 7)
        for sample in samples:
            with self.subTest(sample=sample['id']):
                image = cv2.imdecode(np.fromfile(root / sample['image'], dtype=np.uint8), cv2.IMREAD_COLOR)
                geometry = geometry_from_mask(detector.detect(image))
                self.assertIsNotNone(geometry)
                original = image.copy()
                excluded = np.zeros(image.shape[:2], np.uint8)
                excluded[image.shape[0] // 3:image.shape[0] // 2] = 255
                for mask in (None, excluded):
                    expected = reference_visible_mask(observer, image, geometry, mask)
                    actual = observer.visible_mask(image, geometry, mask)
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(image, original)

    def test_optimized_visibility_is_pixel_exact_for_angles_widths_and_occlusion(self):
        observer = LocalLineObserver()
        rng = np.random.default_rng(6712)
        for h, w in ((1080, 1920), (255, 333), (96, 128)):
            image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            # Include wide bands exceeding remap's single-call dimension limit,
            # horizontal/diagonal bands, border clipping and variable widths.
            geometries = [
                LineGeometry([w * .44, 0], [w * .57, h - 1], 22.5, 28.125),
                LineGeometry([0, h * .4], [w - 1, h * .6], 4., 80.),
                LineGeometry([0, h * .5], [w - 1, h * .5], 90., 90.),
                LineGeometry([2, 0], [w * .2, h - 1], 30., 2.),
                LineGeometry([w * .95, 0], [w * .8, h - 1], 1.2, 2.3),
            ]
            excluded = np.zeros((h, w), np.int8)
            excluded[h // 3:h // 2] = 1
            excluded[h // 2:h * 2 // 3] = -1  # Preserve the old >0 occlusion contract.
            original = image.copy()
            original_excluded = excluded.copy()
            for index, geometry in enumerate(geometries):
                with self.subTest(shape=(h, w), geometry=index):
                    for mask in (None, excluded):
                        expected = reference_visible_mask(observer, image, geometry, mask)
                        actual = observer.visible_mask(image, geometry, mask)
                        np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(image, original)
                    np.testing.assert_array_equal(excluded, original_excluded)

    def test_optimized_visibility_empty_and_invalid_mask_contract(self):
        image = np.zeros((80, 100, 3), np.uint8)
        observer = LocalLineObserver()
        for geometry in (None, LineGeometry([-30, 0], [-30, 79], 5, 5)):
            np.testing.assert_array_equal(observer.visible_mask(image, geometry),
                                          reference_visible_mask(observer, image, geometry))
        with self.assertRaises(ValueError):
            observer.visible_mask(image, LineGeometry([50, 0], [50, 79], 4, 4),
                                  np.zeros((3, 3), np.uint8))


if __name__ == '__main__':
    unittest.main()
