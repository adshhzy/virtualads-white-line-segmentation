"""Strict line support survives mask attachment; independent foreground stays max."""
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from white_line.observations import LineGeometry
from white_line.protection import protection_alpha
from white_line.protection_compositing import (attach_protection, compose_protection_alpha,
    composite_ad, make_protection_renderer, protection_mask_items, render_with_protection)


def line_fixture():
    geometry = LineGeometry([12.25, 4.25], [12.25, 24.75], 3., 3.)
    alpha = protection_alpha((30, 33), geometry, policy='strict', inside_feather_px=.5,
                             margin_px=0., feather_px=0., end_margin_px=0.)
    region = dict(bbox=(0, 0, 33, 30), protection_alpha=alpha,
                  raw_protection_alpha=np.ones_like(alpha))
    return region, alpha


class StrictProtectionCompositingTests(unittest.TestCase):
    def test_raw_baseline_is_not_union_and_alpha_support_is_unchanged(self):
        region, alpha = line_fixture()
        items = protection_mask_items([region])
        actual = compose_protection_alpha(alpha.shape, items)
        self.assertEqual(len(items), 1)
        self.assertEqual(actual.tobytes(), alpha.tobytes())
        self.assertEqual(np.count_nonzero(actual[alpha == 0]), 0)
        self.assertFalse(np.shares_memory(items[0]['mask'], alpha))

    def test_foreground_outside_line_remains_independent_max_protection(self):
        region, alpha = line_fixture()
        foreground = np.zeros_like(alpha)
        foreground[8:15, 23:28] = .8
        items = protection_mask_items([region], foreground_items=[
            dict(bbox=(0, 0, 33, 30), mask=foreground)])
        actual = compose_protection_alpha(alpha.shape, items)
        np.testing.assert_array_equal(actual, np.maximum(alpha, foreground))
        self.assertEqual(actual[10, 25], np.float32(.8))
        self.assertEqual(alpha[10, 25], 0.)

    def test_protection_scope_does_not_depend_on_green_white_or_soil_pixels(self):
        _, alpha = line_fixture()
        ad = np.full((30, 33, 3), (45, 70, 210), np.uint8)
        outside = alpha == 0
        weights = []
        for colour in ((20, 100, 25), (245, 245, 245), (135, 150, 165)):
            original = np.full_like(ad, colour)
            output, effective = composite_ad(original, ad, np.ones_like(alpha), alpha)
            np.testing.assert_array_equal(output[outside], ad[outside])
            np.testing.assert_array_equal(output[alpha == 1], original[alpha == 1])
            weights.append(effective)
        for effective in weights[1:]:
            np.testing.assert_array_equal(effective, weights[0])

    def test_opt_in_guard_rejects_attached_dictionary_even_after_frame_id_change(self):
        region, alpha = line_fixture()
        original = dict(frame_id=10, mask_coor_list=[])
        attached = attach_protection(original, [region], reject_repeated=True)
        self.assertEqual(original, dict(frame_id=10, mask_coor_list=[]))
        self.assertEqual(len(attached['mask_coor_list']), 1)
        np.testing.assert_array_equal(attached['mask_coor_list'][0]['mask'], alpha)
        for frame_id in (10, 11):
            attached['frame_id'] = frame_id
            with self.assertRaisesRegex(ValueError, 'already attached'):
                attach_protection(attached, [region], reject_repeated=True)

    def test_new_frame_dictionary_does_not_retain_prior_line(self):
        region, alpha = line_fixture()
        first = attach_protection(dict(frame_id=10), [region], reject_repeated=True)
        second = attach_protection(dict(frame_id=11), [], reject_repeated=True)
        self.assertEqual(second['mask_coor_list'], [])
        np.testing.assert_array_equal(first['mask_coor_list'][0]['mask'], alpha)
        compatible = attach_protection(dict(frame_id=12), [region])
        self.assertEqual(set(compatible), {'frame_id', 'mask_coor_list'})

    def test_renderer_rejects_second_blur_before_any_render_call(self):
        renderer = SimpleNamespace(mask_builder=SimpleNamespace(radius=3), render_img=Mock())
        region, _ = line_fixture()
        with self.assertRaisesRegex(ValueError, 'mask_radius=0'):
            render_with_protection(renderer, {}, None, {}, [region], reject_repeated=True)
        renderer.render_img.assert_not_called()

    def test_checked_renderer_path_preserves_values_and_guard(self):
        region, alpha = line_fixture()
        renderer = SimpleNamespace(mask_builder=SimpleNamespace(radius=0),
            render_img=Mock(side_effect=lambda data, frame, materials: data))
        attached = render_with_protection(renderer, dict(frame_id=10), None, {}, [region],
                                          reject_repeated=True)
        np.testing.assert_array_equal(attached['mask_coor_list'][0]['mask'], alpha)
        with self.assertRaisesRegex(ValueError, 'already attached'):
            render_with_protection(renderer, attached, None, {}, [region], reject_repeated=True)
        self.assertEqual(renderer.render_img.call_count, 1)

    def test_factory_forces_identity_mask_pass_without_importing_gpu_runtime(self):
        module = ModuleType('virtualads')
        module.ImageRenderer = Mock(return_value=object())
        owner, options = object(), object()
        with patch.dict(sys.modules, {'virtualads': module}):
            make_protection_renderer(owner, options, device='cuda:0')
        module.ImageRenderer.assert_called_once_with(owner, options, device='cuda:0', mask_radius=0)


if __name__ == '__main__':
    unittest.main()
