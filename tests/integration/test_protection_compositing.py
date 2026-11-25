"""CPU contracts; the separate check_protection_renderer script tests real CUDA."""
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.evaluation.compositing import composite_reference
from white_line.protection_compositing import (
    attach_protection, compose_protection_alpha, composite_ad,
    protection_mask_items, render_with_protection,
)


class ProtectionCompositingTests(unittest.TestCase):
    def region(self, alpha=None, bbox=(2, 1, 6, 4)):
        if alpha is None:
            alpha = np.full((3, 4), .75, np.float32)
        return SimpleNamespace(bbox=bbox, protection_alpha=alpha)

    def test_foreground_unions_with_line_and_never_subtracts_it(self):
        region = self.region()
        foreground = {"bbox": (4, 2, 8, 5), "mask": np.ones((3, 4), np.float32)}
        items = protection_mask_items([region], foreground_items=[foreground])
        alpha = compose_protection_alpha((6, 10, 3), items)
        self.assertEqual(alpha[1, 2], .75)
        self.assertEqual(alpha[2, 4], 1.)
        self.assertEqual(alpha[4, 7], 1.)
        self.assertEqual(alpha[0, 0], 0.)
        self.assertEqual(alpha.dtype, np.float32)

    def test_attach_preserves_existing_masks_without_mutating_or_aliasing(self):
        original_mask = np.full((2, 2), .5, np.float32)
        data = {"K": np.eye(3), "mask_coor_list": [{"bbox": (0, 0, 2, 2), "mask": original_mask}]}
        region = self.region()
        output = attach_protection(data, [region])
        self.assertEqual(len(data["mask_coor_list"]), 1)
        self.assertEqual(len(output["mask_coor_list"]), 2)
        self.assertIs(output["K"], data["K"])
        original_mask[:] = 0
        region.protection_alpha[:] = 0
        self.assertTrue(np.all(output["mask_coor_list"][0]["mask"] == .5))
        self.assertTrue(np.all(output["mask_coor_list"][1]["mask"] == .75))

    def test_subpixel_alpha_is_neither_thresholded_nor_feathered_again(self):
        values = np.array([[0., .1, .25, .5, .8, 1.]], np.float32)
        region = {"bbox": (0, 0, 6, 1), "protection_alpha": values}
        alpha = compose_protection_alpha((1, 6), protection_mask_items([region]))
        np.testing.assert_array_equal(alpha, values)

    def test_partial_offscreen_bbox_is_clipped_without_resizing(self):
        values = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
        item = {"bbox": (-2, -1, 2, 2), "mask": values}
        alpha = compose_protection_alpha((3, 4), [item])
        np.testing.assert_array_equal(alpha[:2, :2], values[1:, 2:])
        self.assertFalse(np.any(alpha[:, 2:]))

    def test_unavailable_regions_skip_but_visible_mask_is_not_accepted(self):
        self.assertEqual(protection_mask_items([dict(bbox=None, protection_alpha=None)]), [])
        with self.assertRaisesRegex(ValueError, "protection_alpha"):
            protection_mask_items([dict(bbox=(0, 0, 2, 2), visible_mask=np.ones((2, 2)))])

    def test_reference_preserves_dirt_and_foreground_original_colours(self):
        original = np.array([[[82, 103, 120], [140, 130, 105], [12, 21, 35]]], np.uint8)
        advertisement = np.full_like(original, 220)
        alpha = np.array([[1., .5, 0.]], np.float32)
        result = composite_reference(original, advertisement, alpha)
        np.testing.assert_array_equal(result[:, 0], original[:, 0])
        np.testing.assert_array_equal(result[:, 2], advertisement[:, 2])
        np.testing.assert_array_equal(result[:, 1], [[180, 175, 162]])

    def test_normalized_contract_rejects_255_nonfinite_negative_and_shape(self):
        for values in (np.full((3, 4), 255, np.uint8), np.full((3, 4), np.nan),
                       np.full((3, 4), -.1), np.full((3, 4), 1.1), np.ones((4, 3))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                protection_mask_items([self.region(values)])
        for bbox in ((2., 1, 6, 4), (True, 1, 6, 4), (2, 1, 2, 4), (2, 1, 6)):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                protection_mask_items([self.region(bbox=bbox)])

    def test_reference_validates_frames_and_alpha(self):
        image = np.zeros((3, 4, 3), np.uint8)
        with self.assertRaises(ValueError):
            composite_reference(image, image[:, :2], np.ones((3, 4)))
        with self.assertRaises(ValueError):
            composite_reference(image, image, np.ones((3, 4)) * 255)
        with self.assertRaises(ValueError):
            composite_reference(image.astype(np.float32) + np.nan, image, np.ones((3, 4)))

    def test_reference_ad_uses_max_foreground_union_and_one_quantization(self):
        frame = np.full((1, 4, 3), 40, np.uint8)
        ad = np.full_like(frame, 200)
        ad_alpha = np.array([[1., .5, 1., .5]], np.float32)
        line = np.array([[1., .5, 0., 0.]], np.float32)
        foreground = np.array([[0., .75, 1., 0.]], np.float32)
        image, effective = composite_ad(frame, ad, ad_alpha, line, foreground)
        np.testing.assert_array_equal(effective, [[0., .125, 0., .5]])
        np.testing.assert_array_equal(image[..., 0], [[40, 60, 40, 120]])
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(effective.dtype, np.float32)
        np.testing.assert_array_equal(line, [[1., .5, 0., 0.]])

    def test_wrapper_rejects_renderer_second_feather_pass(self):
        renderer = SimpleNamespace(mask_builder=SimpleNamespace(radius=3))
        with self.assertRaisesRegex(ValueError, "mask_radius=0"):
            render_with_protection(renderer, {}, None, {}, [])


if __name__ == "__main__":
    unittest.main()
