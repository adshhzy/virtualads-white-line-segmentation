import unittest

import numpy as np

from white_line.observations import LineGeometry
from experiments.scenes.protection_scenes import (PROTECTION_CASES, TARGET_IDS, _segment_alpha,
    iter_seven_roi_frames, iter_synthetic_protection_frames, load_seven_roi_priors)


class ProtectionScenesTests(unittest.TestCase):
    def test_seven_originals_have_frozen_diagnostic_priors_and_no_pixel_gt(self):
        manifest = load_seven_roi_priors()
        self.assertFalse(manifest["prior_is_ground_truth"])
        frames = list(iter_seven_roi_frames(derived=False))
        self.assertEqual(len(frames), 7)
        self.assertEqual(len({frame.scene_id for frame in frames}), 7)
        for sample, frame in zip(manifest["samples"], frames):
            self.assertIsNone(frame.paint_gt)
            self.assertIsNone(frame.trench_gt)
            self.assertIsNone(frame.world_to_image)
            self.assertFalse(frame.metadata["calibrated_full_frame"])
            self.assertEqual(frame.image.shape[1::-1], tuple(sample["image_size"]))
            prior = frame.priors["center_midline"]
            np.testing.assert_array_equal(prior["endpoints"], sample["prior_endpoints"])
            np.testing.assert_array_equal(prior["widths"], sample["prior_widths"])

    def test_derived_stills_are_explicit_and_cut_breaks_motion(self):
        iterator = iter_seven_roi_frames(frames=10, seed=91)
        first_scene = [next(iterator) for _ in range(10)]
        self.assertTrue(any(np.any(x.occlusion_mask) for x in first_scene))
        self.assertEqual(sum(x.force_cut for x in first_scene), 1)
        for frame in first_scene:
            self.assertEqual(frame.metadata["kind"], "derived_photo")
            self.assertIsNone(frame.paint_gt)
            if frame.force_cut or frame.frame_id == 0:
                self.assertIsNone(frame.motion_h)
            else:
                self.assertEqual(frame.motion_h.shape, (3, 3))

    def test_finite_coverage_does_not_extend_past_endpoints(self):
        mask = _segment_alpha((48, 64), LineGeometry([25., 10.], [25., 30.], 4., 4.))
        self.assertTrue(np.all(mask[:9] == 0))
        self.assertTrue(np.all(mask[32:] == 0))
        self.assertEqual(mask[20, 25], 1.)
        self.assertTrue(np.any((mask > 0) & (mask < 1)))

    def test_three_target_gt_is_independent_of_perturbed_prior(self):
        a = list(iter_synthetic_protection_frames("missing_weak_pale", frames=3, shape=(180, 320), seed=8))
        b = list(iter_synthetic_protection_frames("prior_bias_jitter", frames=3, shape=(180, 320), seed=8))
        for left, right in zip(a, b):
            self.assertEqual(tuple(left.priors), TARGET_IDS)
            np.testing.assert_array_equal(left.image, right.image)
            np.testing.assert_array_equal(left.paint_gt, right.paint_gt)
            self.assertFalse(np.array_equal(left.priors[TARGET_IDS[0]]["endpoints"], right.priors[TARGET_IDS[0]]["endpoints"]))

    def test_gt_distinguishes_missing_paint_soil_and_foreground(self):
        frames = list(iter_synthetic_protection_frames("missing_weak_pale", frames=8, shape=(180, 320)))
        self.assertTrue(any(np.any(x.foreground_gt) for x in frames))
        self.assertTrue(all(np.any(x.missing_paint_gt) for x in frames))
        self.assertTrue(all(np.any(x.pale_soil_gt) for x in frames))
        for frame in frames:
            self.assertEqual(frame.paint_gt.dtype, np.float32)
            self.assertTrue(np.all((frame.paint_gt >= 0) & (frame.paint_gt <= 1)))
            self.assertTrue(np.all(frame.paint_gt[frame.foreground_gt != 0] == 0))
            self.assertTrue(np.all(frame.paint_gt[frame.pale_soil_gt != 0] < .01))
            self.assertTrue(np.all(frame.trench_gt[frame.paint_gt > .01] != 0))
            self.assertFalse(np.array_equal(frame.trench_gt != 0, frame.paint_gt > .5))

    def test_synthetic_replay_is_deterministic(self):
        first = list(iter_synthetic_protection_frames("zoom_cut_occlusion", frames=8, shape=(96, 160), seed=71))
        second = list(iter_synthetic_protection_frames("zoom_cut_occlusion", frames=8, shape=(96, 160), seed=71))
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left.image, right.image)
            np.testing.assert_array_equal(left.paint_gt, right.paint_gt)
            self.assertEqual(left.force_cut, right.force_cut)
        cut = [x for x in first if x.force_cut]
        self.assertEqual(len(cut), 1)
        self.assertIsNone(cut[0].motion_h)

    def test_invalid_requests_fail(self):
        for kwargs in ({"case": "bad"}, {"frames": 0}, {"fps": 0}, {"shape": (4, 8)}):
            with self.assertRaises(ValueError):
                next(iter_synthetic_protection_frames(**kwargs))


if __name__ == "__main__":
    unittest.main()
