import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from experiments.data.calibrated_data import (TARGET_IDS, WC14_TEMPLATE_YARDS,
    TS_WORLDCUP_TEMPLATE_YARDS, image_to_template_as_world_to_image,
    load_calibrated_manifest, resized_world_to_image, target_segments_world,
    template_target_segments, template_to_world, validate_homography)


class CalibratedDataTests(unittest.TestCase):
    def test_source_target_pixels_survive_coordinate_conversion(self):
        image_to_template = np.array([[.07, -.12, 27], [.01, .11, -30], [.0003, -.0005, 1.]])
        for size in (WC14_TEMPLATE_YARDS, TS_WORLDCUP_TEMPLATE_YARDS):
            raw_pixels = cv2.perspectiveTransform(template_target_segments(size), np.linalg.inv(image_to_template))
            h = image_to_template_as_world_to_image(image_to_template, size)
            world = target_segments_world(size)
            converted_pixels = cv2.perspectiveTransform(world[:, :, :2].copy(), h)
            np.testing.assert_allclose(raw_pixels, converted_pixels, rtol=1e-12, atol=1e-9)
            self.assertTrue((world[:, :, 2] == 0).all())

    def test_template_corners_and_center_are_explicit(self):
        for length, width in (WC14_TEMPLATE_YARDS, TS_WORLDCUP_TEMPLATE_YARDS):
            points = np.array([[[0., 0.], [length, width], [length / 2, width / 2]]])
            result = cv2.perspectiveTransform(points, template_to_world((length, width)))
            np.testing.assert_allclose(result, [[[-52.5, -34.], [52.5, 34.], [0., 0.]]], atol=1e-12)

    def test_wc14_segments_are_not_silently_default_metric_segments(self):
        world = target_segments_world()
        self.assertAlmostEqual(world[1, 0, 0], (18 - 57.5) * 105 / 115)
        self.assertAlmostEqual(world[1, 0, 1], -8 * 68 / 74)
        self.assertAlmostEqual(world[0, 0, 1], -10 * 68 / 74)
        self.assertNotAlmostEqual(world[1, 0, 0], -36.)

    def test_resize_respects_pixel_center_mapping(self):
        h = np.array([[8., 1., 640.], [1., -7., 360.], [.001, .002, 1.]])
        p = np.array([[[0., 0.], [15., -6.]]])
        old = cv2.perspectiveTransform(p, h)
        new = cv2.perspectiveTransform(p, resized_world_to_image(h, (1280, 720), (1920, 1080)))
        np.testing.assert_allclose(new, (old + .5) * 1.5 - .5)

    def test_invalid_transforms_and_sizes_fail(self):
        for h in (np.zeros((3, 3)), np.ones((3, 3)), np.eye(2), np.eye(3) * np.nan):
            with self.assertRaises(ValueError):
                validate_homography(h)
        for size in ((0, 74), (115, np.inf), (115,)):
            with self.assertRaises(ValueError):
                template_to_world(size)
        with self.assertRaises(ValueError):
            resized_world_to_image(np.eye(3), (1280, 720), (-1, 1080))

    def _manifest(self, directory):
        image = np.full((24, 32, 3), 100, np.uint8)
        raw = cv2.imencode(".png", image)[1].tobytes()
        (directory / "frame.png").write_bytes(raw)
        data = {"schema_version": "calibrated-roi-v1", "target_ids": list(TARGET_IDS),
                "segments_world": target_segments_world().tolist(), "frames": [{
                    "image_path": "frame.png", "world_to_image": np.eye(3).tolist(),
                    "image_size": [32, 24], "scene_id": "test", "frame_id": 1, "timestamp_ms": 0.,
                    "calibration_source": "test_fixture", "source_url": "https://example.test/data",
                    "image_sha256": hashlib.sha256(raw).hexdigest()}]}
        path = directory / "manifest.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path, data

    def test_manifest_checks_pixels_and_preserves_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, data = self._manifest(Path(temporary))
            loaded = load_calibrated_manifest(path, verify_images=True)
            self.assertEqual(loaded, data)
            (path.parent / "frame.png").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_calibrated_manifest(path, verify_images=True)

    def test_manifest_rejects_duplicate_scene_time_and_bad_dimensions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path, data = self._manifest(Path(temporary))
            second = dict(data["frames"][0], frame_id=2)
            data["frames"].append(second)
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "increasing"):
                load_calibrated_manifest(path)
            second["scene_id"] = "another_static_scene"
            path.write_text(json.dumps(data), encoding="utf-8")
            load_calibrated_manifest(path, verify_images=True)
            second["image_size"] = [99, 99]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                load_calibrated_manifest(path, verify_images=True)


if __name__ == "__main__":
    unittest.main()
