"""Width-export control preserves every centre observation and fit decision."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tests.detection.test_block_lsd import horizontal_scene
from white_line import _native_lsd as native
from white_line.block_lsd import observe_full_line
from white_line.observations import LineGeometry


class WidthCollectionAssertions:
    def scene(self):
        image, _, _ = horizontal_scene(offset=-4, slope=8.)
        prior = LineGeometry([20., 90.], [380., 90.], 6., 6.)
        occlusion = np.zeros(image.shape[:2], np.uint8)
        occlusion[70:115, 140:180] = 255
        return image, prior, occlusion

    def assert_same_position(self, collected, position_only):
        self.assertIsNotNone(collected.geometry, collected.diagnostics)
        self.assertIsNotNone(position_only.geometry, position_only.diagnostics)
        self.assertEqual(collected.geometry.p0.tobytes(), position_only.geometry.p0.tobytes())
        self.assertEqual(collected.geometry.p1.tobytes(), position_only.geometry.p1.tobytes())
        self.assertEqual(collected.geometry.width0, position_only.geometry.width0)
        self.assertEqual(collected.geometry.width1, position_only.geometry.width1)
        self.assertEqual(collected.samples.tobytes(), position_only.samples.tobytes())
        self.assertEqual(collected.weights.tobytes(), position_only.weights.tobytes())
        self.assertEqual(collected.confidence, position_only.confidence)
        self.assertEqual(collected.support, position_only.support)
        self.assertEqual(collected.residual_px, position_only.residual_px)
        self.assertEqual({key: value for key, value in collected.diagnostics.items() if key != 'timings_ms'},
                         {key: value for key, value in position_only.diagnostics.items() if key != 'timings_ms'})
        self.assertGreater(len(collected.width_samples), 20)
        self.assertEqual(position_only.width_samples, [])


class PythonWidthCollectionTests(WidthCollectionAssertions, unittest.TestCase):
    def test_false_preserves_python_evidence_fit_confidence_and_counters(self):
        image, prior, occlusion = self.scene()
        common = dict(backend='python', occlusion_mask=occlusion)
        collected = observe_full_line(image, prior, collect_width_samples=True, **common)
        position_only = observe_full_line(image, prior, collect_width_samples=False, **common)
        self.assert_same_position(collected, position_only)

    def test_default_keeps_calibration_widths_and_unit_normals(self):
        image, prior, occlusion = self.scene()
        common = dict(backend='python', occlusion_mask=occlusion)
        default = observe_full_line(image, prior, **common)
        explicit = observe_full_line(image, prior, collect_width_samples=True, **common)
        self.assertEqual(default.width_samples, explicit.width_samples)
        self.assertGreater(len(default.width_samples), 20)
        self.assertTrue(all(sample['width_px'] > 0 for sample in default.width_samples))
        np.testing.assert_allclose(np.linalg.norm([sample['normal'] for sample in default.width_samples], axis=1),
                                   1., atol=1e-12)
        accepted_bool = observe_full_line(image, prior, backend='python', collect_width_samples=np.bool_(False))
        self.assertEqual(accepted_bool.width_samples, [])

    def test_collection_option_requires_a_boolean_before_observing(self):
        image, prior, _ = self.scene()
        for value in (None, 0, 1, 'false', [], np.array(True)):
            with self.subTest(value=value):
                with patch('white_line.block_lsd.resolve_observation_frame',
                           side_effect=AssertionError('must validate before image work')):
                    with self.assertRaisesRegex(ValueError, 'must be boolean'):
                        observe_full_line(image, prior, collect_width_samples=value)
                with patch.object(native, '_inputs', side_effect=AssertionError('must validate before backend')):
                    with self.assertRaisesRegex(ValueError, 'must be boolean'):
                        native.sample_tile(None, None, None, prior=prior, radius=25., along_start=0.,
                                           tile_id=0, collect_width_samples=value)


@unittest.skipUnless(native.backend_status()['available'], 'Optional native evidence kernel not built')
class NativeWidthCollectionTests(WidthCollectionAssertions, unittest.TestCase):
    def test_false_preserves_native_evidence_fit_confidence_and_counters(self):
        image, prior, occlusion = self.scene()
        common = dict(backend='native', occlusion_mask=occlusion)
        collected = observe_full_line(image, prior, collect_width_samples=True, **common)
        position_only = observe_full_line(image, prior, collect_width_samples=False, **common)
        self.assert_same_position(collected, position_only)

    def test_native_default_records_keep_normals_but_false_skips_hypot_and_width_conversion(self):
        gray = np.full((51, 161), 35., np.float32)
        gray[22:29] = 180.
        valid = np.ones_like(gray)
        enhanced = native.normalize_tile(gray, valid)[0]
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(enhanced)[0]
        self.assertIsNotNone(lines)
        prior = LineGeometry([0., 0.], [160., 0.], 6., 6.)
        options = dict(prior=prior, radius=25., along_start=0., tile_id=0)
        default, edge_count = native.sample_tile(gray, valid, lines, **options)
        with patch.object(native.math, 'hypot', side_effect=AssertionError('width-only work must be skipped')):
            compact, compact_count = native.sample_tile(gray, valid, lines,
                collect_width_samples=False, **options)
        self.assertEqual(edge_count, compact_count)
        self.assertEqual(len(default), len(compact))
        self.assertGreater(sum(record['paired'] for record in default), 3)
        for full, position in zip(default, compact):
            self.assertEqual(full['point'].tobytes(), position['point'].tobytes())
            for key in ('along', 'offset', 'quality', 'paired', 'tile_id'):
                self.assertEqual(full[key], position[key])
            self.assertIsNone(position['width_px'])
            self.assertNotIn('normal', position)
            if full['paired']:
                self.assertGreater(full['width_px'], 0.)
                self.assertIn('normal', full)

    def test_native_capacity_fallback_respects_collection_without_changing_evidence(self):
        image, prior, occlusion = self.scene()
        common = dict(backend='native', occlusion_mask=occlusion)
        with patch.object(native, '_sample_tile_impl', return_value=None):
            collected = observe_full_line(image, prior, collect_width_samples=True, **common)
            position_only = observe_full_line(image, prior, collect_width_samples=False, **common)
        self.assertGreater(collected.diagnostics['native_fallback_tiles'], 0)
        self.assert_same_position(collected, position_only)


if __name__ == '__main__':
    unittest.main()
