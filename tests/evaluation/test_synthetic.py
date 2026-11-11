"""Generator and scoring sanity checks; no detector or timing benchmark."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from experiments.evaluation.evaluate_synthetic import (
    Prediction, SyntheticFrame, analytic_band, evaluate_synthetic,
    generate_sequence, mask_iou, score_sequence, summarize,
)
from white_line.observations import LineGeometry


class SyntheticTests(unittest.TestCase):
    def test_generator_is_reproducible_and_labels_remain_separate(self):
        first = generate_sequence("worn_occlusion", 12, (96, 128), seed=17)
        second = generate_sequence("worn_occlusion", 12, (96, 128), seed=17)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a.image, b.image)
            np.testing.assert_array_equal(a.visible_mask, b.visible_mask)
            self.assertEqual(int(a.visible_mask[a.occlusion_mask != 0].sum()), 0)
            self.assertTrue(np.all((a.visible_mask == 0) | (a.geometry_mask != 0)))
        dropout = next(sample for sample in first if sample.event == "complete_observation_dropout")
        self.assertIsNotNone(dropout.geometry)
        self.assertGreater(int(dropout.geometry_mask.sum()), 0)
        self.assertEqual(int(dropout.visible_mask.sum()), 0)

    def test_known_normal_offset_is_not_hidden_by_temporal_stability(self):
        geometry = LineGeometry([45., 0.], [45., 95.], 5., 5.)
        truth = analytic_band((96, 128), geometry)
        shifted = geometry.translated(4., 0.)
        shifted_mask = analytic_band((96, 128), shifted)
        sequence, predictions = [], []
        for index in range(3):
            sequence.append(SyntheticFrame(np.zeros((96, 128, 3), np.uint8), geometry,
                                           truth, truth, np.zeros_like(truth),
                                           np.eye(3) if index else None, False, "visible", index, index * 40.))
            predictions.append(Prediction(shifted, shifted_mask, shifted_mask, "TRACKING", 1., True))
        rows = score_sequence(sequence, predictions, "offset", "test")
        summary = summarize(rows, 25.)
        self.assertAlmostEqual(summary["center_mae_conditional_px"], 4.)
        self.assertAlmostEqual(summary["center_mae_penalized_px"], 4.)
        self.assertAlmostEqual(summary["width_mae_conditional_px"], 0.)
        self.assertAlmostEqual(summary["motion_compensated_error_change_std_px"], 0.)
        self.assertLess(summary["geometry_iou_mean_target_frames"], .2)
        self.assertEqual(summary["missing_count"], 0)

    def test_missing_predictions_stay_in_denominator(self):
        sample = generate_sequence("pan_zoom", 8, (96, 128))[0]
        empty = np.zeros((96, 128), np.uint8)
        prediction = Prediction(None, empty, empty, "LOST", 1., False)
        summary = summarize(score_sequence([sample], [prediction], "missing", "test"), 30.)
        self.assertEqual(summary["missing_rate_on_target_frames"], 1.)
        self.assertEqual(summary["geometry_iou_mean_target_frames"], 0.)
        self.assertEqual(summary["center_mae_penalized_px"], 160.)
        self.assertIsNone(summary["center_mae_conditional_px"])
        self.assertEqual(mask_iou(empty, empty)[0], 1.)
        self.assertEqual(mask_iou(empty, sample.geometry_mask)[0], 0.)

    def test_rotation_error_cannot_cancel_in_spatial_jitter_rms(self):
        truth = LineGeometry([45., 0.], [45., 95.], 5., 5.)
        angled = LineGeometry([42., 0.], [48., 95.], 5., 5.)
        mask = analytic_band((96, 128), truth)
        sequence = [SyntheticFrame(np.zeros((96, 128, 3), np.uint8), truth, mask, mask,
                                   np.zeros_like(mask), np.eye(3) if i else None,
                                   False, "visible", i, i * 40.) for i in range(2)]
        predictions = [Prediction(line, analytic_band((96, 128), line), mask,
                                  "TRACKING", 1., True) for line in (truth, angled)]
        rows = score_sequence(sequence, predictions, "rotation", "test")
        self.assertAlmostEqual(rows[1]["motion_compensated_error_change_px"], 0.)
        self.assertGreater(rows[1]["motion_compensated_residual_change_rms_px"], 1.)
        self.assertGreater(summarize(rows, 25.)["motion_compensated_residual_change_rms_px"], 1.)

    def test_nonempty_output_is_rejected_before_generation_or_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            sentinel = output / "keep.txt"
            sentinel.write_text("unchanged", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                evaluate_synthetic(output)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")
            self.assertEqual(len(list(output.iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
