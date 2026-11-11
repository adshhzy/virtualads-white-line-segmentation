import copy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.integration.check_protection_renderer import _data_and_ad
from white_line.render_inputs import (PreparedFrameAdvertisement, StaticProjectedAdvertisement,
                                      identity_fixture_camera, project_ad_parameters)


class RecordingRenderer:
    def __init__(self):
        self.mask_builder = SimpleNamespace(radius=0)
        self.calls = []
        self.fail = False

    def render_img(self, data, frame, materials):
        self.calls.append(dict(data=copy.deepcopy(data), frame=frame.copy(),
                               materials={k: v.copy() for k, v in materials.items()},
                               identities={k: id(v) for k, v in materials.items()}))
        if self.fail:
            raise RuntimeError("simulated renderer failure")
        output = frame.copy()
        output[0, 0, 0] = int(data.get("frame_id", 0)) % 256
        return output


class PreparedFrameAdvertisementTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((13, 19, 3), 35, np.uint8)
        self.renderer = RecordingRenderer()
        self.adapter = PreparedFrameAdvertisement()

    def test_material_is_exact_old_fixture_for_dtypes_and_noncontiguous_inputs(self):
        rng = np.random.RandomState(714)
        for dtype in (np.uint8, np.float16, np.float32, np.float64, np.int16, np.bool_):
            with self.subTest(dtype=dtype):
                ad = (rng.uniform(0, 255, self.frame.shape)).astype(dtype)
                alpha = rng.uniform(0, 1, self.frame.shape[:2]).astype(dtype)
                ad, alpha = ad[:, ::-1], alpha[:, ::-1]
                old, bank = _data_and_ad(self.frame, ad, alpha)
                self.adapter.render(self.renderer, self.frame, ad, alpha, [], frame_id=1)
                new = self.renderer.calls[-1]
                np.testing.assert_array_equal(new["materials"][("check", 1)], bank[("check", 1)])
                for field in ("K", "w2c", "dist_coeffs"):
                    np.testing.assert_array_equal(new["data"][field], old[field])
                np.testing.assert_array_equal(new["data"]["ad_params_1"][0]["m_inv"], old["ad_params_1"][0]["m_inv"])
        self.adapter.render(self.renderer, self.frame, None, None, [], frame_id=2)
        np.testing.assert_array_equal(self.renderer.calls[-1]["materials"][("check", 1)],
                                      _data_and_ad(self.frame)[1][("check", 1)])

    def test_same_frame_id_updates_all_values_and_reuses_only_storage(self):
        ad = np.zeros_like(self.frame)
        alpha = np.zeros(self.frame.shape[:2], np.float32)
        camera = identity_fixture_camera(self.frame.shape)
        patch = np.zeros((2, 3), np.float32)
        region = dict(bbox=(2, 3, 5, 5), protection_alpha=patch)
        first = self.adapter.render(self.renderer, self.frame, ad, alpha, [region], frame_id=7, camera=camera)
        held = first.copy()
        ad[:] = 250
        alpha[:] = .31
        patch[:] = .6
        camera["K"][0, 0] = 902
        self.frame[:] = 123
        self.adapter.render(self.renderer, self.frame, ad, alpha, [region], frame_id=7, camera=camera)
        before, after = self.renderer.calls
        self.assertEqual(before["identities"], after["identities"])
        self.assertNotEqual(before["data"]["imgs_raw_version"], after["data"]["imgs_raw_version"])
        self.assertEqual(after["data"]["K"][0, 0], 902)
        np.testing.assert_array_equal(after["data"]["mask_coor_list"][0]["mask"], patch)
        np.testing.assert_array_equal(after["frame"], self.frame)
        np.testing.assert_array_equal(after["materials"][("check", 1)], _data_and_ad(self.frame, ad, alpha)[1][("check", 1)])
        np.testing.assert_array_equal(first, held)
        self.assertEqual(self.adapter.workspace_info()["allocations"], 1)
        self.assertEqual(self.adapter.workspace_info()["retained_bytes"], self.frame.shape[0] * self.frame.shape[1] * 16)

    def test_validation_and_render_failure_recover_without_stale_revision(self):
        ad = self.frame.copy()
        alpha = np.ones(self.frame.shape[:2], np.float32)
        for bad in (np.nan, np.inf, -.1, 1.1):
            alpha[0, 0] = bad
            with self.assertRaises(ValueError):
                self.adapter.render(self.renderer, self.frame, ad, alpha, [], frame_id=0)
        self.assertEqual(self.adapter.workspace_info()["allocations"], 0)
        self.assertEqual(len(self.renderer.calls), 0)
        alpha.fill(.5)
        self.renderer.fail = True
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            self.adapter.render(self.renderer, self.frame, ad, alpha, [], frame_id=0)
        failed_revision = self.renderer.calls[-1]["data"]["imgs_raw_version"]
        self.renderer.fail = False
        alpha.fill(.75)
        self.adapter.render(self.renderer, self.frame, ad, alpha, [], frame_id=0)
        self.assertGreater(self.renderer.calls[-1]["data"]["imgs_raw_version"], failed_revision)
        self.assertTrue(np.all(self.renderer.calls[-1]["materials"][("check", 1)][..., 3] == .75 * 255))

    def test_workspace_bound_and_shape_replacement(self):
        adapter = PreparedFrameAdvertisement(max_workspace_bytes=self.frame.shape[0] * self.frame.shape[1] * 16)
        adapter.render(self.renderer, self.frame, None, None, [], frame_id=0)
        with self.assertRaises(ValueError):
            adapter.render(self.renderer, np.zeros((20, 30, 3), np.uint8), None, None, [], frame_id=1)
        adapter.render(self.renderer, np.zeros((8, 9, 3), np.uint8), None, None, [], frame_id=1)
        self.assertEqual(adapter.workspace_info()["retained_bytes"], 8 * 9 * 16)
        self.assertEqual(adapter.workspace_info()["allocations"], 2)

    def test_rejects_borrowed_renderer_output(self):
        renderer = RecordingRenderer()
        renderer.render_img = lambda data, frame, materials: frame
        with self.assertRaisesRegex(ValueError, "independent-output"):
            self.adapter.render(renderer, self.frame, None, None, [], frame_id=0)


class StaticProjectedAdvertisementTests(unittest.TestCase):
    def test_owned_asset_stable_revision_live_camera_matrix_mask_and_frame(self):
        source = np.full((7, 11, 4), 124, np.float32)
        adapter = StaticProjectedAdvertisement({("a", 1): source}, content_version="art-1")
        renderer = RecordingRenderer()
        frame = np.zeros((30, 40, 3), np.uint8)
        matrix = np.eye(3, dtype=np.float32)
        data = {**identity_fixture_camera(frame.shape), "frame_id": 4, "imgs_raw_version": 999,
                "ad_params_1": [dict(ad_placement_id="a", ad_id=1, bbox=(1, 2, 12, 9), m_inv=matrix)]}
        patch = np.ones((2, 2), np.float32)
        regions = [dict(bbox=(2, 3, 4, 5), protection_alpha=patch)]
        output = adapter.render(renderer, data, frame, regions)
        held = output.copy()
        source.fill(0)
        matrix[0, 2] = 4
        data["K"][0, 0] = 500
        data["ad_params_1"][0]["bbox"] = (3, 4, 14, 11)
        patch.fill(.4)
        frame.fill(98)
        adapter.render(renderer, data, frame, regions)
        before, after = renderer.calls
        self.assertEqual(before["identities"], after["identities"])
        self.assertEqual(after["data"]["imgs_raw_version"], "art-1")
        self.assertEqual(data["imgs_raw_version"], 999)
        self.assertTrue(np.all(after["materials"][("a", 1)] == 124))
        self.assertEqual(after["data"]["K"][0, 0], 500)
        self.assertEqual(after["data"]["ad_params_1"][0]["m_inv"][0, 2], 4)
        self.assertEqual(after["data"]["ad_params_1"][0]["bbox"], (3, 4, 14, 11))
        np.testing.assert_array_equal(after["data"]["mask_coor_list"][0]["mask"], patch)
        np.testing.assert_array_equal(output, held)

    def test_replacement_atomic_explicit_version_and_failure_recovery(self):
        source = np.ones((4, 5, 4), np.uint8)
        adapter = StaticProjectedAdvertisement({("a", 1): source})
        with self.assertRaises(ValueError):
            adapter.replace_materials({("a", 1): source * 7}, content_version=0)
        bad = source.astype(np.float32)
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            adapter.replace_materials({("a", 1): bad}, content_version=1)
        self.assertEqual(adapter.material_info()["content_version"], 0)
        adapter.replace_materials({("a", 1): source * 7}, content_version=1)
        renderer = RecordingRenderer()
        frame = np.zeros((6, 8, 3), np.uint8)
        renderer.fail = True
        with self.assertRaises(RuntimeError):
            adapter.render(renderer, {}, frame, [])
        renderer.fail = False
        adapter.render(renderer, {}, frame, [])
        self.assertTrue(np.all(renderer.calls[-1]["materials"][("a", 1)] == 7))
        self.assertEqual(adapter.material_info()["content_version"], 1)


class ProjectedAdvertisementTests(unittest.TestCase):
    def test_projective_scale_invariant_with_renderer_legacy_denominator(self):
        h = np.array([[1.8, .1, 3.], [.05, 1.6, 7.], [.001, -.0003, 1.]])
        material = np.array([[.8, 0, 0], [0, 1.1, 0], [0, 0, 1.]])
        reference = project_ad_parameters((100, 160), h, material, (31, 47), placement_id="a", ad_id=1)
        x0, y0, x1, y1 = reference["bbox"]
        points = np.array([[0, 0, 1], [x1-x0-1, y1-y0-1, 1], [(x1-x0-1)/2, (y1-y0-1)/2, 1]], np.float32)

        def renderer_samples(matrix):
            values = points @ matrix.T
            return values[:, :2] / (values[:, 2:] + np.float32(1e-8))
        expected = renderer_samples(reference["m_inv"])
        for scale in (1e12, -1e12, 1e-12, -1e-12, -1.):
            with self.subTest(scale=scale):
                actual = project_ad_parameters((100, 160), scale*h, material, (31, 47), placement_id="a", ad_id=1)
                self.assertEqual(actual["bbox"], reference["bbox"])
                np.testing.assert_allclose(renderer_samples(actual["m_inv"]), expected, atol=1e-5, rtol=1e-6)
                self.assertAlmostEqual(float(actual["m_inv"][2] @ points[2]), 1., places=6)

    def test_perspective_clipping_preserves_roi_local_inverse(self):
        camera = np.array([[1.5, .2, -17.], [.1, 1.8, 9.], [.001, .002, 1.]])
        material_world = np.array([[1.2, 0, 3.], [0, .7, 1.], [0, 0, 1.]])
        item = project_ad_parameters((60, 80), camera, material_world, (42, 55), placement_id="ad", ad_id=3)
        self.assertEqual(item["bbox"][0], 0)
        x0, y0, x1, y1 = item["bbox"]
        local = np.array([[0, 0, 1], [x1 - x0 - 1, y1 - y0 - 1, 1], [3, 7, 1]], np.float64)
        actual = local @ item["m_inv"].T
        global_points = local.copy()
        global_points[:, :2] += [x0, y0]
        expected = global_points @ np.linalg.inv(camera @ material_world).T
        np.testing.assert_allclose(actual[:, :2] / actual[:, 2:], expected[:, :2] / expected[:, 2:], atol=1e-5)
        first = item["m_inv"].copy()
        camera[0, 2] += 9
        changed = project_ad_parameters((60, 80), camera, material_world, (42, 55), placement_id="ad", ad_id=3)
        self.assertFalse(np.array_equal(first, changed["m_inv"]))
        np.testing.assert_array_equal(item["m_inv"], first)

    def test_offscreen_singular_horizon_and_invalid_inputs(self):
        identity = np.eye(3)
        outside = identity.copy()
        outside[0, 2] = 500
        self.assertIsNone(project_ad_parameters((20, 30), outside, identity, (4, 7), placement_id="a", ad_id=1))
        singular = identity.copy()
        singular[0] = 0
        horizon = identity.copy()
        horizon[2] = [1, 0, -2]
        for bad in (singular, horizon, identity * np.nan):
            with self.assertRaises(ValueError):
                project_ad_parameters((20, 30), bad, identity, (4, 7), placement_id="a", ad_id=1)
        inverse_horizon = np.array([[1., 0., 0.], [0., 1., 0.], [.08, .08, 1.]])
        with self.assertRaisesRegex(ValueError, "ROI crosses"):
            project_ad_parameters((30, 40), inverse_horizon, identity, (101, 101), placement_id="a", ad_id=1)
        for kwargs in (dict(padding=-1), dict(transparency=np.nan), dict(transparency=1.1)):
            with self.assertRaises(ValueError):
                project_ad_parameters((20, 30), identity, identity, (4, 7), placement_id="a", ad_id=1, **kwargs)


if __name__ == "__main__":
    unittest.main()
