import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from experiments.data.calibrated_data import TARGET_IDS as CALIBRATED_IDS, target_segments_world
from experiments.scenes.full_line_scenes import (CHILD_SEGMENTS_WORLD, PARENT_SEGMENTS_WORLD,
    TARGET_IDS, _parents_from_template, _project_geometry, _view_h,
    iter_full_line_sequence, iter_real_full_line_frames, iter_seven_full_line_frames)


class FullLineScenesTests(unittest.TestCase):
    def test_children_are_strict_finite_subsegments(self):
        for child, parent in zip(CHILD_SEGMENTS_WORLD, PARENT_SEGMENTS_WORLD):
            np.testing.assert_array_equal(child[:, 0], parent[:, 0])
            self.assertGreater(child[0, 1], parent[0, 1])
            self.assertLess(child[1, 1], parent[1, 1])
        np.testing.assert_allclose(PARENT_SEGMENTS_WORLD[1:, :, 1], [[-20.16, 20.16], [-20.16, 20.16]])

    def test_default_warmup_gives_six_clear_close_views_per_parent(self):
        views = [0, 0, 0]
        for index in range(18):
            target = min(2, index * 3 // 18)
            matrix = _view_h(index, 18, 30, (1080, 1920), "parent_rescue")
            geometry = _project_geometry(PARENT_SEGMENTS_WORLD[target], .12, matrix)
            self.assertGreaterEqual(min(geometry.width0, geometry.width1), 3.)
            self.assertTrue(np.all(geometry.p0 >= 0))
            self.assertTrue(np.all(geometry.p1 < [1920, 1080]))
            views[target] += 1
        self.assertEqual(views, [6, 6, 6])

    def test_phases_and_truth_never_become_width_priors(self):
        frames = list(iter_full_line_sequence("parent_rescue", warmup_frames=3, live_frames=3, shape=(108, 192)))
        self.assertEqual([x.phase for x in frames], ["warmup"] * 3 + ["live"] * 3)
        self.assertEqual(len({x.metadata["width_session_id"] for x in frames}), 1)
        for frame in frames:
            self.assertEqual(frame.priors, {})
            self.assertEqual(frame.parent_priors, {})
            self.assertNotIn("physical_width_m", frame.__dict__)
            self.assertEqual(frame.metadata["truth"]["physical_width_m"], .12)
            self.assertEqual(frame.parent_segments_world.shape, (3, 2, 2))
            self.assertEqual(frame.segments_world.shape, (3, 2, 2))
            self.assertTrue(np.all(frame.paint_gt <= frame.parent_paint_gt + 1e-6))

    def test_live_child_damage_keeps_external_parent_support(self):
        frames = list(iter_full_line_sequence("parent_rescue", warmup_frames=0, live_frames=2, shape=(270, 480)))
        for frame in frames:
            outside_child = frame.trench_gt == 0
            self.assertGreater(float(frame.parent_paint_gt[outside_child].sum()), float(frame.paint_gt.sum()))
            self.assertTrue(np.any(frame.missing_paint_gt))
            self.assertTrue(np.all(frame.paint_gt[frame.missing_paint_gt != 0] < .01))
            self.assertTrue(np.all(frame.trench_gt[frame.paint_gt > 0] != 0))

    def test_jitter_changes_only_input_calibration_not_pixels_or_true_motion(self):
        left = list(iter_full_line_sequence("parent_rescue", warmup_frames=1, live_frames=2, shape=(108, 192), seed=8))
        right = list(iter_full_line_sequence("projection_jitter", warmup_frames=1, live_frames=2, shape=(108, 192), seed=8))
        for a, b in zip(left, right):
            np.testing.assert_array_equal(a.image, b.image)
            np.testing.assert_array_equal(a.paint_gt, b.paint_gt)
            if a.motion_h is not None:
                np.testing.assert_array_equal(a.motion_h, b.motion_h)
        self.assertFalse(np.array_equal(left[-1].world_to_image, right[-1].world_to_image))

    def test_cut_and_foreground_truth(self):
        frames = list(iter_full_line_sequence("zoom_cut_occlusion", warmup_frames=1, live_frames=8, shape=(108, 192)))
        self.assertEqual(sum(f.force_cut for f in frames), 1)
        self.assertTrue(any(np.any(f.foreground_gt) for f in frames))
        for frame in frames:
            self.assertTrue(np.all(frame.paint_gt[frame.foreground_gt != 0] == 0))
            self.assertTrue(np.all(frame.parent_paint_gt[frame.foreground_gt != 0] == 0))
            if frame.force_cut:
                self.assertIsNone(frame.motion_h)

    def test_seven_crop_adapter_does_not_invent_parent_or_physical_width(self):
        iterator = iter_seven_full_line_frames(warmup_frames=2, live_frames=2)
        first = [next(iterator) for _ in range(4)]
        self.assertEqual([f.phase for f in first], ["warmup", "warmup", "live", "live"])
        for frame in first:
            self.assertIsNone(frame.world_to_image)
            self.assertIsNone(frame.parent_segments_world)
            self.assertIsNone(frame.parent_paint_gt)
            self.assertEqual(frame.metadata["parent_support"], "cropped-no-parent-support")
            self.assertNotIn("truth", frame.metadata)
            self.assertEqual(frame.metadata["injected_prior_width_scale"], 1.)
            for target in frame.priors:
                np.testing.assert_array_equal(frame.priors[target]["widths"], frame.parent_priors[target]["widths"])
                np.testing.assert_array_equal(frame.priors[target]["endpoints"], frame.parent_priors[target]["endpoints"])

    def test_template_parents_share_the_child_coordinate_conversion(self):
        for size in ((115., 74.), (114.83, 74.37)):
            parents = _parents_from_template(size)
            children = target_segments_world(size)[:, :, :2]
            np.testing.assert_allclose(parents[:, :, 0], children[:, :, 0], atol=1e-12)
            self.assertTrue(np.all(parents[:, 0, 1] < children[:, 0, 1]))
            self.assertTrue(np.all(parents[:, 1, 1] > children[:, 1, 1]))
            np.testing.assert_allclose(parents[0, :, 1], [-34., 34.])

    def test_real_adapter_keeps_separate_sessions_and_has_no_pixel_gt(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            raw = cv2.imencode(".png", np.full((72, 128, 3), 80, np.uint8))[1].tobytes()
            (directory / "image.png").write_bytes(raw)
            rows = []
            for scene in ("a", "b"):
                for index in range(3):
                    rows.append({"scene_id": scene, "frame_id": index, "timestamp_ms": index * 40.,
                        "image_path": "image.png", "image_size": [128, 72], "world_to_image": np.eye(3).tolist(),
                        "calibration_source": "test fixture", "source_url": "https://example.test/fixture",
                        "image_sha256": hashlib.sha256(raw).hexdigest()})
            data = {"schema_version": "calibrated-roi-v1", "target_ids": list(CALIBRATED_IDS),
                    "segments_world": target_segments_world().tolist(), "source_template": {"size_yards": [115., 74.]},
                    "sequence_type": "real_contiguous_broadcast_frames", "frames": rows, "replay_fps": 25.}
            path = directory / "manifest.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            frames = list(iter_real_full_line_frames(path, warmup_frames=1))
            self.assertEqual([x.phase for x in frames], ["warmup", "live", "live"] * 2)
            self.assertEqual(len({x.metadata["width_session_id"] for x in frames}), 2)
            self.assertTrue(all(x.paint_gt is None for x in frames))
            self.assertTrue(all("truth" not in x.metadata for x in frames))

    def test_invalid_arguments_fail(self):
        for kwargs in ({"case": "bad"}, {"warmup_frames": -1}, {"live_frames": 0}, {"shape": (8, 10)}, {"fps": 0}):
            with self.assertRaises(ValueError):
                next(iter_full_line_sequence(**kwargs))


if __name__ == "__main__":
    unittest.main()
