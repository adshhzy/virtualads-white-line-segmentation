"""Behaviour checks for current-pixel evidence, independent of temporal fusion."""
import unittest
import json
from pathlib import Path

import cv2

import numpy as np

from white_line.local_evidence import LocalLineObserver
from experiments.legacy.observations import LineGeometry, render_band
from white_line.soft_visibility import SoftVisibilityEstimator


class SoftVisibilityTests(unittest.TestCase):
    def setUp(self):
        self.estimator = SoftVisibilityEstimator()

    @staticmethod
    def scene(width=12, center=80, shape=(120, 160)):
        image = np.full((*shape, 3), 70, np.uint8)
        truth = LineGeometry([center, 0], [center, shape[0] - 1], width, width)
        image[render_band(shape, truth) != 0] = 220
        return image, truth

    def test_underestimated_width_recovers_supported_outer_pixels(self):
        image, _ = self.scene()
        narrow = LineGeometry([80, 0], [80, 119], 4, 4)
        evidence = self.estimator.compute(image, narrow)
        self.assertEqual(render_band(image.shape, narrow)[60, 85], 0)
        self.assertTrue(evidence.eligible[60, 85])
        self.assertGreaterEqual(float(evidence.confidence[60, 85]), .58)
        self.assertFalse(evidence.eligible[60, 88])

    def test_weak_gate_cap_retains_continuous_soft_geometry_penalty(self):
        self.estimator = SoftVisibilityEstimator(background_mode="robust_weak")
        image = np.full((120, 160, 3), 70, np.uint8)
        image[:, 74:87] = 76
        narrow = LineGeometry([80, 0], [80, 119], 4, 4)
        result = self.estimator.compute(image, narrow)
        self.assertLess(float(result.confidence[60, 86]), float(result.confidence[60, 80]))
        self.assertGreaterEqual(float(result.confidence[60, 86]), .58)
        self.assertEqual(render_band(image.shape, narrow)[60, 86], 0)

    def test_one_pixel_geometry_jitter_changes_less_than_old_hard_clip(self):
        image, _ = self.scene()
        narrow = LineGeometry([80, 0], [80, 119], 4, 4)
        shifted = narrow.translated(1, 0)
        original_soft = self.estimator.compute(image, narrow).confidence >= .58
        shifted_soft = self.estimator.compute(image, shifted).confidence >= .58
        observer = LocalLineObserver()
        original_hard = observer.visible_mask(image, narrow) != 0
        shifted_hard = observer.visible_mask(image, shifted) != 0
        self.assertLess(np.count_nonzero(original_soft != shifted_soft),
                        np.count_nonzero(original_hard != shifted_hard))
        self.assertGreater(np.count_nonzero(original_soft), np.count_nonzero(original_hard))

    def test_nonzero_occlusion_excludes_current_pixels(self):
        image, truth = self.scene()
        occlusion = np.zeros(image.shape[:2], np.int16)
        occlusion[40:70, 72:89] = -1  # Every nonzero value means excluded.
        image[occlusion != 0] = 250
        evidence = self.estimator.compute(image, truth, occlusion)
        self.assertFalse(evidence.eligible[occlusion != 0].any())
        self.assertFalse(evidence.confidence[occlusion != 0].any())
        self.assertGreater(float(evidence.confidence[20, 80]), .58)

    def test_occluded_side_background_is_excluded_not_used_as_turf(self):
        image, truth = self.scene(width=6)
        # One entire background side is a bright distractor with external mask.
        image[:, 91:110] = 250
        occlusion = np.zeros(image.shape[:2], np.uint8)
        occlusion[:, 91:110] = 1
        contaminated = self.estimator.compute(image, truth)
        excluded = self.estimator.compute(image, truth, occlusion)
        self.assertGreater(float(excluded.confidence[60, 80]),
                           float(contaminated.confidence[60, 80]))
        self.assertGreater(float(excluded.confidence[60, 80]), .58)
        self.assertGreater(excluded.diagnostics['single_sided_background_profiles'], 0)

    def test_unknown_background_cannot_support_unoccluded_paint(self):
        image, truth = self.scene(width=6)
        occlusion = np.full(image.shape[:2], 255, np.uint8)
        occlusion[:, 76:85] = 0  # Paint remains unoccluded, both backgrounds unknown.
        evidence = self.estimator.compute(image, truth, occlusion)
        self.assertFalse(evidence.eligible.any())
        self.assertFalse(evidence.confidence.any())
        self.assertEqual(evidence.diagnostics['background_valid_fraction'], 0.)

    def test_sparse_bright_background_contamination_uses_robust_statistics(self):
        image, truth = self.scene(width=6)
        reference = self.estimator.compute(image, truth)
        image[:, 91:92] = 250  # One of four normal offsets, on one side only.
        contaminated = self.estimator.compute(image, truth)
        self.assertAlmostEqual(float(reference.confidence[60, 80]),
                               float(contaminated.confidence[60, 80]), places=6)

    def test_near_edge_has_valid_single_side_without_borrowing_border(self):
        image, truth = self.scene(width=4, center=2, shape=(80, 24))
        evidence = self.estimator.compute(image, truth)
        self.assertGreater(float(evidence.confidence[40, 0]), .58)
        self.assertGreater(evidence.diagnostics['single_sided_background_profiles'], 0)
        uniform = self.estimator.compute(np.full_like(image, 220), truth)
        self.assertFalse(uniform.eligible.any())
        self.assertFalse(uniform.confidence.any())

    def test_search_boundary_restricts_unrelated_bright_regions(self):
        image, truth = self.scene(width=6)
        image[:, 110:130] = 255
        evidence = self.estimator.compute(image, truth)
        self.assertFalse(evidence.search_mask[:, 110:130].any())
        self.assertFalse(evidence.confidence[:, 110:130].any())
        self.assertFalse(evidence.eligible[:, 110:130].any())

    def test_close_background_samples_do_not_crop_away_structure_samples(self):
        estimator = SoftVisibilityEstimator(background_samples=2, background_step_px=.1)
        image = np.full((120, 160, 3), 70, np.uint8)
        image[:, 46:56] = 76
        line = LineGeometry([50.5, 0], [50.5, 119], 10, 10)
        full = estimator.compute(image, line)
        self.assertGreaterEqual(float(full.confidence[60, 50]), .58)
        self.assertGreaterEqual(float(full.structural_support[60, 50]), .75)
        x0, y0, x1, y1 = estimator.processing_bounds(image.shape, line)
        crop = estimator.compute(image[y0:y1, x0:x1], line.translated(-x0, -y0))
        np.testing.assert_array_equal(full.confidence[y0:y1, x0:x1], crop.confidence)
        np.testing.assert_array_equal(full.structural_support[y0:y1, x0:x1], crop.structural_support)

    def test_continuous_low_contrast_line_can_cold_start_with_structure(self):
        image = np.full((80, 100, 3), 210, np.uint8)
        image[:, 49:52] = 216  # Positive but below the strong contrast threshold.
        geometry = LineGeometry([50, 0], [50, 79], 4, 4)
        evidence = self.estimator.compute(image, geometry)
        self.assertTrue(evidence.eligible[40, 50])
        self.assertGreaterEqual(float(evidence.confidence[40, 50]), .58)
        self.assertEqual(float(evidence.structural_support[40, 50]), 1.)
        self.assertTrue((evidence.confidence[6:-6, 49:52] >= .58).all())
        self.assertEqual(evidence.diagnostics['strong_eligible_pixels'], 0)
        self.assertGreater(evidence.diagnostics['weak_only_eligible_pixels'], 0)
        self.assertGreaterEqual(evidence.diagnostics['strong_contrast_threshold_p50'], 8.)
        self.assertGreater(evidence.diagnostics['structure_recovered_pixels'], 0)

    def test_actual_acceptance_threshold_maps_to_entry_score(self):
        image = np.full((80, 100, 3), 70, np.uint8)
        image[:, 49:52] = 78
        geometry = LineGeometry([50, 0], [50, 79], 4, 4)
        estimator = SoftVisibilityEstimator(structure_contrast_ratio=1., structure_weak_cap=24.)
        evidence = estimator.compute(image, geometry)
        self.assertAlmostEqual(float(evidence.confidence[40, 50]), .58, places=6)
        self.assertTrue(evidence.confidence[40, 50] >= .58)

    def test_robust_dense_sides_resist_a_single_background_texture_row(self):
        self.estimator = SoftVisibilityEstimator(background_mode="robust_weak")
        image = np.full((120, 160, 3), 70, np.uint8)
        image[:, 78:83] = 78
        line = LineGeometry([80, 0], [80, 119], 6, 6)
        reference = self.estimator.compute(image, line)
        image[40, 91:96] = 100
        image[40, 65:70] = 100
        contaminated = self.estimator.compute(image, line)
        self.assertAlmostEqual(float(reference.confidence[40, 80]),
                               float(contaminated.confidence[40, 80]), places=6)
        self.assertGreaterEqual(float(contaminated.confidence[40, 80]), .58)

    def test_strong_context_keeps_exact_transverse_rejection(self):
        self.estimator = SoftVisibilityEstimator(background_mode="robust_weak")
        image = np.full((120, 160, 3), 70, np.uint8)
        image[:, 78:83] = 150
        # Even when a dense background median would hide this one bright row,
        # current transverse evidence remains authoritative on strong paint.
        image[40, 65:70] = 160
        image[40, 91:96] = 160
        line = LineGeometry([80, 0], [80, 119], 6, 6)
        result = self.estimator.compute(image, line)
        self.assertLess(float(result.confidence[40, 80]), .58)
        self.assertGreater(result.diagnostics['strong_context_exact_pixels'], 0)

    def test_short_broad_highlight_is_not_lost_between_background_profiles(self):
        self.estimator = SoftVisibilityEstimator(background_mode="robust_weak")
        # A coarse 64-profile background can skip a short highlight on a long
        # line. Dense side sampling must still see its full transverse width.
        image = np.full((1080, 160, 3), 70, np.uint8)
        image[501:517, 60:101] = 110
        line = LineGeometry([80, 0], [80, 1079], 4, 4)
        result = self.estimator.compute(image, line)
        self.assertFalse((result.confidence >= .58).any())
        self.assertGreaterEqual(result.diagnostics['dense_side_profile_count'], 540)

    def test_unoccluded_bright_paint_border_uses_exact_side_fallback(self):
        self.estimator = SoftVisibilityEstimator(background_mode="robust_weak")
        image, line = self.scene(width=6)
        occlusion = np.zeros(image.shape[:2], np.uint8)
        occlusion[42:59] = 255
        image[occlusion != 0] = 250
        result = self.estimator.compute(image, line, occlusion)
        self.assertGreaterEqual(float(result.confidence[41, 80]), .58)
        self.assertGreaterEqual(float(result.confidence[59, 80]), .58)
        self.assertFalse(result.confidence[occlusion != 0].any())
        self.assertGreater(result.diagnostics['exact_side_fallback_pixels'], 0)

    def test_invalid_next_side_profile_cannot_raise_an_observed_anchor(self):
        self.estimator = SoftVisibilityEstimator(background_mode="robust_weak")
        image = np.full((119, 160, 3), 70, np.uint8)
        image[:, 78:83] = 78
        image[40, 78:83] = 95
        image[40, 65:70] = 100
        image[40, 91:96] = 100
        occlusion = np.zeros(image.shape[:2], np.uint8)
        occlusion[42:59] = 255
        image[occlusion != 0] = 250
        line = LineGeometry([80, 0], [80, 118], 6, 6)
        result = self.estimator.compute(image, line, occlusion)
        self.assertTrue(result.eligible[40, 80])
        self.assertGreaterEqual(float(result.confidence[40, 80]), .58)
        self.assertGreater(float(result.structural_support[40, 80]), 0.)

    def test_structured_subthreshold_evidence_remains_available_for_accumulation(self):
        shape = (128, 160)
        # The surrounding texture increases the robust threshold; the faint
        # continuous line still supplies observed transverse/along-line support.
        rng = np.random.default_rng(19687)
        gray = np.clip(70 + rng.normal(0, 8, shape), 0, 255).astype(np.uint8)
        image = np.repeat(gray[..., None], 3, axis=2)
        image[:, 78:83] = 76
        geometry = LineGeometry([80, 0], [80, 127], 6, 6)
        evidence = self.estimator.compute(image, geometry)
        accumulating = (evidence.eligible & (evidence.structural_support >= .6)
                        & (evidence.confidence >= .42) & (evidence.confidence < .58))
        self.assertGreater(np.count_nonzero(accumulating), 0)

    def test_isolated_lights_and_wide_bright_turf_do_not_cold_start(self):
        geometry = LineGeometry([80, 0], [80, 119], 4, 4)
        isolated = np.full((120, 160, 3), 70, np.uint8)
        isolated[49:52, 79:82] = 220
        result = self.estimator.compute(isolated, geometry)
        self.assertFalse((result.confidence >= .58).any())
        self.assertFalse(result.structural_support.any())
        broad = np.full_like(isolated, 70)
        broad[:, 61:100] = 110
        result = self.estimator.compute(broad, geometry)
        self.assertFalse((result.confidence >= .58).any())
        self.assertFalse(result.structural_support.any())

    def test_real_bright_segment_endpoint_is_kept_without_filling_dark_hole(self):
        image = np.full((120, 160, 3), 70, np.uint8)
        image[10:50, 78:83] = 150
        image[70:110, 78:83] = 150
        geometry = LineGeometry([80, 0], [80, 119], 6, 6)
        result = self.estimator.compute(image, geometry)
        self.assertGreaterEqual(float(result.confidence[49, 80]), .58)
        self.assertGreaterEqual(float(result.confidence[70, 80]), .58)
        self.assertFalse(result.confidence[50:70].any())
        self.assertFalse(result.structural_support[50:70].any())

    def test_current_dark_absent_subfloor_or_occluded_pixels_remain_ineligible(self):
        geometry = LineGeometry([50, 0], [50, 79], 4, 4)
        for paint in (40, 70, 74):
            with self.subTest(paint=paint):
                image = np.full((80, 100, 3), 70, np.uint8)
                image[:, 49:52] = paint
                evidence = self.estimator.compute(image, geometry)
                self.assertFalse(evidence.eligible.any())
                self.assertFalse(evidence.confidence.any())
        image[:, 49:52] = 76
        occlusion = np.zeros(image.shape[:2], np.uint8)
        occlusion[:, 49:52] = 1
        evidence = self.estimator.compute(image, geometry, occlusion)
        self.assertFalse(evidence.eligible.any())
        self.assertFalse(evidence.confidence.any())

    def test_weak_retention_gate_preserves_strong_scores_and_search(self):
        strict = SoftVisibilityEstimator(weak_contrast_ratio=1.)
        shape = (128, 180)
        rng = np.random.default_rng(8103)
        for geometry in (LineGeometry([70, 0], [76, 127], 4, 8),
                         LineGeometry([0, 30], [179, 110], 8, 4),
                         LineGeometry([2, 0], [2, 127], 4, 4)):
            image = rng.integers(60, 80, size=(*shape, 3), dtype=np.uint8)
            band = render_band(shape, geometry) != 0
            for contrast in (6, 12, 35, 100):
                current = image.copy()
                current[band] += contrast
                original = strict.compute(current, geometry)
                weak = self.estimator.compute(current, geometry)
                np.testing.assert_array_equal(weak.confidence >= .58, original.confidence >= .58)
                np.testing.assert_array_equal(weak.confidence[original.eligible],
                                              original.confidence[original.eligible])
                np.testing.assert_array_equal(weak.search_mask, original.search_mask)
                self.assertTrue(weak.eligible[original.eligible].all())

    def test_extreme_turf_variation_has_bounded_noise_threshold(self):
        rng = np.random.default_rng(5041)
        image = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
        geometry = LineGeometry([80, 0], [80, 119], 6, 6)
        result = self.estimator.compute(image, geometry)
        # Both sides are observable; only the explicit maximum soft geometry
        # multiplier (1.35) may increase the capped strict appearance threshold.
        self.assertEqual(result.diagnostics['single_sided_background_profiles'], 0)
        self.assertLessEqual(result.diagnostics['strong_contrast_threshold_p95'], 24. * 1.35)

    def test_noisy_grass_and_real_holes_are_not_filled_by_geometry(self):
        shape = (192, 256)
        rng = np.random.default_rng(31415)
        gray = np.clip(70 + rng.normal(0, 6, shape), 0, 255).astype(np.uint8)
        absent = np.repeat(gray[..., None], 3, axis=2)
        geometry = LineGeometry([128, 0], [128, 191], 8, 8)
        absent_result = self.estimator.compute(absent, geometry)
        self.assertLess(np.count_nonzero(absent_result.confidence >= .58),
                        .01 * np.count_nonzero(absent_result.search_mask))
        truth = render_band(shape, geometry) != 0
        hole = np.zeros(shape, bool)
        hole[75:105] = truth[75:105]
        truth[75:105] = False
        present = absent.copy()
        present[truth] += 35
        result = self.estimator.compute(present, geometry)
        mask = result.confidence >= .58
        self.assertGreater(np.count_nonzero(mask & truth), .9 * np.count_nonzero(truth))
        self.assertLess(np.count_nonzero(mask & hole), .03 * np.count_nonzero(hole))

    def test_contract_inputs_unchanged_and_bounded_uncertainty(self):
        image, truth = self.scene()
        occlusion = np.zeros(image.shape[:2], np.uint8)
        original, original_mask = image.copy(), occlusion.copy()
        result = self.estimator.compute(image, truth, occlusion)
        self.assertEqual(result.confidence.dtype, np.float32)
        self.assertEqual(result.search_mask.dtype, np.uint8)
        self.assertEqual(result.eligible.dtype, np.bool_)
        self.assertEqual(result.structural_support.dtype, np.float32)
        self.assertTrue(((result.structural_support >= 0) & (result.structural_support <= 1)).all())
        self.assertTrue(np.isfinite(result.confidence).all())
        self.assertTrue(((result.confidence >= 0) & (result.confidence <= 1)).all())
        self.assertTrue(np.isin(result.search_mask, [0, 255]).all())
        self.assertFalse(result.confidence[~result.eligible].any())
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(occlusion, original_mask)
        wider = self.estimator.compute(image, truth, uncertainty_px=2)
        capped = self.estimator.compute(image, truth, uncertainty_px=10000)
        self.assertGreater(wider.diagnostics['search_pixels'], result.diagnostics['search_pixels'])
        self.assertEqual(capped.diagnostics['search_margin_px'], 32.)
        empty = self.estimator.compute(image, None)
        self.assertFalse(empty.confidence.any())
        self.assertFalse(empty.search_mask.any())
        self.assertFalse(empty.eligible.any())

    def test_modes_preserve_dark_holes_occlusion_and_unknown_background(self):
        for mode in ("v3", "robust_weak"):
            with self.subTest(mode=mode):
                self.estimator = SoftVisibilityEstimator(background_mode=mode)
                self.test_nonzero_occlusion_excludes_current_pixels()
                self.test_unknown_background_cannot_support_unoccluded_paint()
                self.test_current_dark_absent_subfloor_or_occluded_pixels_remain_ineligible()
                self.test_real_bright_segment_endpoint_is_kept_without_filling_dark_hole()
                self.test_noisy_grass_and_real_holes_are_not_filled_by_geometry()
                self.test_processing_bounds_preserve_full_frame_evidence()
                image, line = self.scene()
                self.assertEqual(self.estimator.compute(image, line).diagnostics['background_mode'], mode)
                self.assertEqual(self.estimator.compute(image, None).diagnostics['background_mode'], mode)

    def test_default_and_explicit_v3_match_frozen_arrays_on_all_seven_images(self):
        from white_line.baselines.weak_v3.soft_visibility import SoftVisibilityEstimator as FrozenEstimator
        from white_line.baselines.weak_v3.tracker import TemporalLineTracker as FrozenTracker
        root = Path(__file__).resolve().parents[2]
        samples = json.loads((root / 'data/manifest.json').read_text())['samples']
        self.assertEqual(len(samples), 7)
        frozen = FrozenEstimator()
        candidates = (SoftVisibilityEstimator(), SoftVisibilityEstimator(background_mode="v3"))
        for sample in samples:
            image = cv2.imdecode(np.frombuffer((root / sample['image']).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            old_line = FrozenTracker().process(image, 0, 0.).geometry
            line = (None if old_line is None else
                    LineGeometry(old_line.p0, old_line.p1, old_line.width0, old_line.width1))
            for uncertainty in (0., 1.5, 5.):
                with self.subTest(sample=sample['id'], uncertainty=uncertainty):
                    expected = frozen.compute(image, old_line, uncertainty_px=uncertainty)
                    for estimator in candidates:
                        actual = estimator.compute(image, line, uncertainty_px=uncertainty)
                        for name in ('confidence', 'search_mask', 'eligible', 'structural_support'):
                            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))

    def test_invalid_arguments_fail_explicitly(self):
        image, truth = self.scene()
        for uncertainty in [-1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                self.estimator.compute(image, truth, uncertainty_px=uncertainty)
        with self.assertRaises(ValueError):
            self.estimator.compute(image, truth, np.zeros((1, 2)))
        with self.assertRaises(ValueError):
            self.estimator.compute(image.astype(float), truth)
        with self.assertRaises(ValueError):
            SoftVisibilityEstimator(min_background_samples=13)
        for mode in ("legacy", "unknown", None, 1):
            with self.assertRaises(ValueError):
                SoftVisibilityEstimator(background_mode=mode)
        for ratio in (0, -1, 1.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                SoftVisibilityEstimator(weak_contrast_ratio=ratio)
        for minimum in (0, -1, 8.1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                SoftVisibilityEstimator(weak_min_contrast=minimum)
        for ratio in (0, -1, 1.01, np.inf, np.nan):
            with self.assertRaises(ValueError):
                SoftVisibilityEstimator(structure_contrast_ratio=ratio)
        with self.assertRaises(ValueError):
            SoftVisibilityEstimator(max_noise_threshold=7.)
        with self.assertRaises(ValueError):
            SoftVisibilityEstimator(structure_weak_cap=4.)

    def test_processing_bounds_preserve_full_frame_evidence(self):
        shape = (320, 480)
        rng = np.random.default_rng(2718)
        for geometry in [LineGeometry([102, 0], [126, 319], 7, 13),
                         LineGeometry([0, 140], [479, 183], 9, 7),
                         LineGeometry([0, 0], [479, 319], 4, 12),
                         LineGeometry([2, 0], [2, 319], 4, 4)]:
            image = rng.integers(60, 80, size=(*shape, 3), dtype=np.uint8)
            image[render_band(shape, geometry) != 0] = 220
            occlusion = np.zeros(shape, np.uint8)
            occlusion[140:150, :] = 1
            with self.subTest(geometry=geometry.to_dict()):
                full = self.estimator.compute(image, geometry, occlusion, 2.)
                x0, y0, x1, y1 = self.estimator.processing_bounds(shape, geometry, 2.)
                cropped = self.estimator.compute(image[y0:y1, x0:x1],
                    geometry.translated(-x0, -y0), occlusion[y0:y1, x0:x1], 2.)
                restored = np.zeros_like(full.confidence)
                restored[y0:y1, x0:x1] = cropped.confidence
                restored_eligible = np.zeros_like(full.eligible)
                restored_eligible[y0:y1, x0:x1] = cropped.eligible
                restored_search = np.zeros_like(full.search_mask)
                restored_search[y0:y1, x0:x1] = cropped.search_mask
                restored_structure = np.zeros_like(full.structural_support)
                restored_structure[y0:y1, x0:x1] = cropped.structural_support
                np.testing.assert_array_equal(full.search_mask, restored_search)
                np.testing.assert_array_equal(full.eligible, restored_eligible)
                np.testing.assert_allclose(full.confidence, restored, rtol=0, atol=2e-6)
                np.testing.assert_array_equal(full.confidence >= .58, restored >= .58)
                np.testing.assert_array_equal(full.structural_support, restored_structure)


if __name__ == '__main__':
    unittest.main()
