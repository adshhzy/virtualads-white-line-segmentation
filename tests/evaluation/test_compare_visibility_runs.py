"""Performance-equivalence checker must separate metadata from pixel changes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scripts.audits.compare_visibility_runs import compare_runs


class VisibilityRunComparisonTests(unittest.TestCase):
    def make_run(self, folder, *, diagnostics=None, pixel=False):
        folder.mkdir()
        mask = np.zeros((4, 4), np.uint8)
        if pixel:
            mask[1, 1] = 255
        cv2.imwrite(str(folder / "mask.png"), mask)
        row = {"frame_id": 0, "geometry": None, "status": "LOST", "latency_ms": 1.,
               "visibility_diagnostics": diagnostics or {}, "paths": {"visible_mask": "mask.png"}}
        (folder / "frames.jsonl").write_text(json.dumps(row) + "\n")
        (folder / "report.json").write_text(json.dumps({"settings": {}, "runs": {
            "static/auto": {"methods": {"new_soft": {"frames_jsonl": "frames.jsonl"}}}}}))

    def test_explicit_sampling_statistics_changes_are_separate(self):
        with TemporaryDirectory() as name:
            a, b = Path(name) / "a", Path(name) / "b"
            self.make_run(a, diagnostics={"weak_contrast_threshold_p50": 6.})
            self.make_run(b, diagnostics={"weak_contrast_threshold_p50": 7.,
                "threshold_statistics_domain": "actual_candidate_pixels", "structure_sampled_pixels": 2})
            result = compare_runs(a, b)
            self.assertTrue(result["arrays_exact"])
            self.assertTrue(result["output_equivalent"])
            self.assertFalse(result["all_exactly_equal"])
            self.assertEqual(len(result["diagnostics_changes"]), 3)

    def test_changed_statistics_without_domain_fail(self):
        with TemporaryDirectory() as name:
            a, b = Path(name) / "a", Path(name) / "b"
            self.make_run(a, diagnostics={"weak_contrast_threshold_p50": 6.})
            self.make_run(b, diagnostics={"weak_contrast_threshold_p50": 7.})
            self.assertFalse(compare_runs(a, b)["output_equivalent"])

    def test_motion_or_temporal_diagnostics_still_fail(self):
        with TemporaryDirectory() as name:
            a, b = Path(name) / "a", Path(name) / "b"
            self.make_run(a, diagnostics={"history_pixels": 1})
            self.make_run(b, diagnostics={"history_pixels": 2})
            self.assertFalse(compare_runs(a, b)["required_semantics_exact"])

    def test_one_changed_pixel_fails(self):
        with TemporaryDirectory() as name:
            a, b = Path(name) / "a", Path(name) / "b"
            self.make_run(a)
            self.make_run(b, pixel=True)
            result = compare_runs(a, b)
            self.assertFalse(result["arrays_exact"])
            self.assertFalse(result["output_equivalent"])
            self.assertEqual(result["differences"][0]["changed_values"], 1)


if __name__ == "__main__":
    unittest.main()
