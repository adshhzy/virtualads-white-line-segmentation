"""Saved-mask diagnostics must account for moving crop origins and missing output."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scripts.diagnostics.diagnose_calibrated_temporal import diagnose


class CalibratedArtifactToolTests(unittest.TestCase):
    def test_dynamic_crop_translation_is_not_jitter_and_missing_is_not_zero(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            mask = np.zeros((20, 20), np.uint8)
            mask[3:17, 8:11] = 255
            extent = np.full(mask.shape, 255, np.uint8)
            for name, image in (("line", mask), ("extent", extent), ("empty", np.zeros_like(mask))):
                success, data = cv2.imencode(".png", image)
                self.assertTrue(success)
                (root / (name + ".png")).write_bytes(data.tobytes())
            frames = []
            for index, (dx, dy) in enumerate(((0, 0), (3, -1))):
                frames.append({"scene_id": "camera_a", "frame_id": index,
                    "timestamp_ms": index * 40., "world_to_image": [[1., 0., dx], [0., 1., dy], [0., 0., 1.]],
                    "regions": [{"region_id": "center_midline", "bbox": [10 + dx, 20 + dy, 30 + dx, 40 + dy],
                        "artifacts": {"visible_mask": "line.png", "target_extent": "extent.png",
                                      "weak_v3_auto_mask": "line.png" if index == 0 else "empty.png"}}]})
            frames.append({**frames[-1], "scene_id": "camera_b", "frame_id": 0, "timestamp_ms": 0.})
            (root / "report.json").write_text(json.dumps({"source_sha256": {}, "frames": frames}), encoding="utf-8")
            result = diagnose(root)
            self.assertEqual(result["skipped_scene_boundaries"], 1)
            self.assertEqual(result["methods"]["calibrated"]["scored_pairs"], 1)
            self.assertEqual(result["methods"]["calibrated"]["mean_aligned_xor_over_union"], 0.)
            self.assertEqual(result["methods"]["weak_v3_auto"]["missing_output_pairs"], 1)
            self.assertIsNone(result["methods"]["weak_v3_auto"]["mean_aligned_xor_over_union"])
            self.assertEqual(result["common_scored_pairs"]["count"], 0)


if __name__ == "__main__":
    unittest.main()
