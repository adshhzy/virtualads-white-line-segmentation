"""Calibrated replay must preserve coordinate, provenance and artifact contracts."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from experiments.evaluation.evaluate_calibrated import (
    _read_image, _write_image, generate_synthetic_manifest, load_manifest, run_manifest,
)


IDS = ("center_midline", "left_penalty_front", "right_penalty_front")


class RecordingSegmenter:
    """Deterministic ROI results isolate serialization from detector behavior."""
    def __init__(self):
        self.calls = []

    def process(self, image, frame_id, timestamp_ms, **kwargs):
        self.calls.append((image.copy(), frame_id, timestamp_ms, kwargs))
        regions = []
        for index, region_id in enumerate(IDS):
            if index == 1:
                regions.append(SimpleNamespace(region_id=region_id, bbox=None,
                    projected_endpoints=np.array([[-30., -10.], [-20., 10.]]),
                    status="out_of_frame", geometry_band=None, visible_mask=None,
                    visible_confidence=None, diagnostics={"reason": "outside image"}, timings_ms={"total": .1}))
                continue
            bbox = (8 + 30 * index, 6, 24 + 30 * index, 30)
            mask = np.zeros((24, 16), np.uint8)
            mask[3:21, 7:9] = 255
            confidence = (mask != 0).astype(np.float32) * np.float32(.625)
            regions.append(SimpleNamespace(region_id=region_id, bbox=bbox,
                projected_endpoints=np.array([[bbox[0] + 8., 9.], [bbox[0] + 8., 27.]]),
                status="visible", geometry_band=mask.copy(), visible_mask=mask,
                visible_confidence=confidence, diagnostics={"input": "projection"}, timings_ms={"total": .5}))
        def compose():
            mask = np.zeros(image.shape[:2], np.uint8)
            for region in regions:
                if region.bbox is not None:
                    x0, y0, x1, y1 = region.bbox
                    mask[y0:y1, x0:x1] |= region.visible_mask
            return mask
        return SimpleNamespace(regions=regions, timings_ms={"total": 1.1},
                               diagnostics={"reset": frame_id == 0}, compose_full_frame_mask=compose)


class CalibratedRunnerTests(unittest.TestCase):
    def _manifest(self, root, *, two=False):
        image = np.zeros((80, 120, 3), np.uint8)
        image[:, :] = (25, 100, 35)
        image[:, 16:18] = 230
        _write_image(root / "image.png", image)
        digest = hashlib.sha256((root / "image.png").read_bytes()).hexdigest()
        row = {"image_path": "image.png", "image_sha256": digest, "image_size": [120, 80],
               "scene_id": "photo_a", "frame_id": 0, "timestamp_ms": 0.,
               "world_to_image": [[1., 0., 60.], [0., 1., 40.], [0., 0., 1.]],
               "calibration_source": "test", "source_url": "https://example.org/test"}
        rows = [row]
        if two:
            rows.append({**row, "scene_id": "photo_b", "force_cut": True})
        payload = {"schema_version": 1, "dataset": "contract fixture", "frames": rows,
                   "segments_world": [[[0., -9., 0.], [0., 9., 0.]],
                                      [[-36., -7., 0.], [-36., 7., 0.]],
                                      [[36., -7., 0.], [36., 7., 0.]]]}
        path = root / "manifest.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path, payload, image

    def test_manifest_rejects_changed_pixels_and_singular_calibration(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path, payload, image = self._manifest(root)
            _, rows = load_manifest(path)
            # Windows CI TEMP can use RUNNER~1 while the loader returns the
            # canonical long path; compare canonical paths on both sides.
            self.assertEqual(rows[0]["resolved_image_path"], (root / "image.png").resolve())
            changed = image.copy()
            changed[1, 2] = 255
            _write_image(root / "image.png", changed)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_manifest(path)
            payload["frames"][0].pop("image_sha256")
            payload["frames"][0]["world_to_image"] = [[0., 0., 0.]] * 3
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "nonsingular"):
                load_manifest(path)

    def test_dimension_mismatch_does_not_enter_segmenter(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path, payload, _ = self._manifest(root)
            payload["frames"][0]["image_size"] = [121, 80]
            path.write_text(json.dumps(payload), encoding="utf-8")
            segmenter = RecordingSegmenter()
            with self.assertRaisesRegex(ValueError, "dimensions disagree"):
                run_manifest(path, root / "output", segmenter=segmenter, baseline=False, video=False)
            self.assertEqual(segmenter.calls, [])

    def test_fullframe_crop_artifacts_keep_offscreen_identity_and_no_fake_accuracy(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path, payload, original = self._manifest(root, two=True)
            segmenter = RecordingSegmenter()
            with patch("experiments.evaluation.evaluate_calibrated._source_hashes", return_value={"fixture": "stable"}):
                report = run_manifest(path, root / "output", segmenter=segmenter, baseline=False, video=False)
            self.assertEqual(len(segmenter.calls), 2)
            self.assertEqual(segmenter.calls[0][3]["segments_world"], payload["segments_world"])
            self.assertEqual(segmenter.calls[1][3]["scene_id"], "photo_b")
            self.assertTrue(segmenter.calls[1][3]["force_cut"])
            self.assertEqual(report["statistics"]["statuses"], {"visible": 4, "out_of_frame": 2})
            self.assertNotIn("iou", json.dumps(report).lower())
            for frame in report["frames"]:
                self.assertEqual([region["region_id"] for region in frame["regions"]], list(IDS))
                self.assertTrue(frame["scene_changed"])
                region = frame["regions"][0]
                crop = _read_image(root / "output" / region["artifacts"]["input"])
                np.testing.assert_array_equal(crop, original[6:30, 8:24])
                confidence = _read_image(root / "output" / region["artifacts"]["confidence_u16"], cv2.IMREAD_UNCHANGED)
                self.assertEqual(confidence.dtype, np.uint16)
                self.assertEqual(int(confidence.max()), round(.625 * 65535))
                self.assertEqual(frame["regions"][1]["artifacts"], {})
                overlay = _read_image(root / "output" / frame["artifacts"]["overlay"])
                self.assertEqual(overlay.shape, original.shape)
                composed = _read_image(root / "output" / frame["artifacts"]["full_mask"], cv2.IMREAD_UNCHANGED)
                self.assertEqual(composed.shape, original.shape[:2])
                self.assertEqual(np.count_nonzero(composed), 72)
            self.assertTrue((root / "output" / "timings.csv").is_file())
            self.assertIn("out_of_frame", (root / "output" / "index.html").read_text(encoding="utf-8"))

    def test_resize_transforms_pixel_centres_and_preserves_source_dimensions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path, payload, _ = self._manifest(root)
            segmenter = RecordingSegmenter()
            with patch("experiments.evaluation.evaluate_calibrated._source_hashes", return_value={"fixture": "stable"}):
                report = run_manifest(path, root / "output", segmenter=segmenter, baseline=False,
                                      video=False, resize=[240, 160])
            passed = segmenter.calls[0]
            self.assertEqual(passed[0].shape, (160, 240, 3))
            scale = np.array([[2., 0., .5], [0., 2., .5], [0., 0., 1.]])
            np.testing.assert_allclose(passed[3]["world_to_image"], scale @ np.asarray(payload["frames"][0]["world_to_image"]))
            self.assertEqual(report["frames"][0]["image_size"], [120, 80])
            self.assertEqual(report["frames"][0]["processed_image_size"], [240, 160])
            self.assertTrue(report["frames"][0]["resize_applied"])

    def test_synthetic_sequence_has_real_fullframes_known_motion_and_occlusion(self):
        with TemporaryDirectory() as folder:
            path = generate_synthetic_manifest(Path(folder), frames=5, width=640, height=360, fps=25.)
            payload, rows = load_manifest(path)
            self.assertEqual(payload["schema_version"], "calibrated-roi-v1")
            self.assertEqual(payload["target_ids"], list(IDS))
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[1]["timestamp_ms"], 40.)
            self.assertEqual(len({row["scene_id"] for row in rows}), 1)
            self.assertFalse(np.array_equal(rows[0]["world_to_image"], rows[1]["world_to_image"]))
            self.assertEqual(_read_image(rows[0]["resolved_image_path"]).shape, (360, 640, 3))
            occlusion = _read_image(rows[2]["resolved_occlusion_path"], cv2.IMREAD_GRAYSCALE)
            self.assertGreater(np.count_nonzero(occlusion), 0)
            self.assertIn("not real-football validation", payload["purpose"])


if __name__ == "__main__":
    unittest.main()
