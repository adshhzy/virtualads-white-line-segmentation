"""Fixture transforms and arrival schedules used by the ordering benchmark."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from scripts.benchmarks.benchmark_synchronous_ordering import (arrival_permutation,
    bounded_batches, core_call_arguments, transformed_view, view_matrix)
from experiments.scenes.full_line_scenes import (PARENT_SEGMENTS_WORLD, CHILD_SEGMENTS_WORLD,
    iter_full_line_sequence)
from white_line.projected_regions import project_regions


class SyncOrderingBenchmarkTests(unittest.TestCase):
    def test_each_bounded_batch_submits_every_input_once_and_includes_earliest(self):
        expected = {1: [0], 2: [1, 0], 3: [2, 1, 0], 4: [3, 1, 0, 2]}
        for count, permutation in expected.items():
            self.assertEqual(arrival_permutation(count), permutation)
            self.assertEqual(sorted(permutation), list(range(count)))
        for count in (0, 5):
            with self.assertRaises(ValueError):
                arrival_permutation(count)
        batches = list(bounded_batches(range(13)))
        self.assertEqual([len(batch) for batch in batches], [2, 4, 4, 3])
        self.assertEqual([item for batch in batches for item in batch], list(range(13)))

    def test_in_frame_views_project_one_two_or_three_parents_and_transform_motion(self):
        image = np.full((1080, 1920, 3), (30, 90, 40), np.uint8)
        matrix = np.array([[22.2, 0., 960.], [0., 12., 540.], [0., 0., 1.]])
        motion = np.array([[1., 0., 2.], [0., 1., -1.], [0., 0., 1.]])
        sample = SimpleNamespace(image=image, scene_id='test', frame_id=18,
            timestamp_ms=600., phase='live', world_to_image=matrix,
            parent_segments_world=PARENT_SEGMENTS_WORLD, segments_world=CHILD_SEGMENTS_WORLD,
            motion_h=motion, force_cut=False, occlusion_mask=np.zeros(image.shape[:2], np.uint8),
            priors={}, parent_priors={}, metadata={})
        before = image.copy()
        for view, expected in (('one', 1), ('two', 2), ('three', 3)):
            transform = view_matrix(view, image.shape[:2])
            packet = transformed_view(sample, view)
            np.testing.assert_array_equal(packet.world_to_image, transform @ matrix)
            np.testing.assert_array_equal(packet.motion_h, transform @ motion @ np.linalg.inv(transform))
            self.assertEqual(packet.image.shape, image.shape)
            self.assertEqual(packet.metadata['expected_observed_parents'], expected)
            projected = project_regions(image.shape, packet.world_to_image,
                segments=PARENT_SEGMENTS_WORLD, physical_line_width=.12)
            self.assertEqual(sum(region.bbox is not None for region in projected), expected)
            inverse = np.linalg.inv(transform)
            source_corners = cv2.perspectiveTransform(np.array([[[0., 0.], [1919., 1079.]]]), inverse)[0]
            self.assertTrue(np.all(source_corners >= 0))
            self.assertTrue(np.all(source_corners <= [1919., 1079.]))
        np.testing.assert_array_equal(image, before)

    def test_three_parent_view_preserves_generator_pixels_geometry_and_occlusion(self):
        # Keep the raw synthetic camera view: no scale/crop may hide the third
        # parent or change the supplied calibration, image or foreground pixels.
        for sample in iter_full_line_sequence('projection_jitter', warmup_frames=0,
                live_frames=3, shape=(240, 426), seed=20261030):
            packet = transformed_view(sample, 'three')
            np.testing.assert_array_equal(view_matrix('three', sample.image.shape[:2]), np.eye(3))
            np.testing.assert_array_equal(packet.image, sample.image)
            np.testing.assert_array_equal(packet.occlusion_mask, sample.occlusion_mask)
            np.testing.assert_array_equal(packet.world_to_image, sample.world_to_image)
            np.testing.assert_array_equal(packet.motion_h, sample.motion_h)
            parents = project_regions(packet.image.shape, packet.world_to_image,
                segments=packet.parent_segments_world, physical_line_width=.12)
            self.assertTrue(all(parent.bbox is not None for parent in parents))
            self.assertEqual(packet.metadata['expected_observed_parents'], 3)

    def test_cut_kwargs_ignore_cross_shot_motion_without_mutating_packet(self):
        sample = SimpleNamespace(scene_id='main', occlusion_mask=None,
            force_cut=False, metadata={}, motion_h=np.eye(3), world_to_image=None,
            priors={'center_midline': {}}, parent_priors={'center_midline': {}})
        method, kwargs = core_call_arguments(sample, True)
        self.assertEqual(method, 'process_projected')
        self.assertTrue(kwargs['force_cut'])
        self.assertIsNone(kwargs['motion_h'])
        self.assertIsNotNone(sample.motion_h)
        _, continuous = core_call_arguments(sample, False)
        self.assertFalse(continuous['force_cut'])
        self.assertIs(continuous['motion_h'], sample.motion_h)


if __name__ == '__main__':
    unittest.main()
