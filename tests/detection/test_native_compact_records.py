"""Live matrix records preserve the original dictionary-based observer exactly."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tests.detection.test_block_lsd import horizontal_scene
from white_line import _native_lsd as native
from white_line import block_lsd
from white_line.observations import LineGeometry


@unittest.skipUnless(native.backend_status()['available'], 'Optional native evidence kernel not built')
class NativeCompactRecordsTests(unittest.TestCase):
    def assert_observation_exact(self, expected, actual):
        self.assertIsNotNone(expected.geometry, expected.diagnostics)
        self.assertIsNotNone(actual.geometry, actual.diagnostics)
        self.assertEqual(expected.geometry.p0.tobytes(), actual.geometry.p0.tobytes())
        self.assertEqual(expected.geometry.p1.tobytes(), actual.geometry.p1.tobytes())
        self.assertEqual(expected.geometry.width0, actual.geometry.width0)
        self.assertEqual(expected.geometry.width1, actual.geometry.width1)
        self.assertEqual(expected.samples.tobytes(), actual.samples.tobytes())
        self.assertEqual(expected.weights.tobytes(), actual.weights.tobytes())
        self.assertEqual(expected.confidence, actual.confidence)
        self.assertEqual(expected.support, actual.support)
        self.assertEqual(expected.residual_px, actual.residual_px)
        self.assertEqual(expected.width_samples, actual.width_samples)
        self.assertEqual({key: value for key, value in expected.diagnostics.items() if key != 'timings_ms'},
                         {key: value for key, value in actual.diagnostics.items() if key != 'timings_ms'})

    def test_owned_matrix_rows_match_public_position_records_and_survive_later_calls(self):
        gray = np.full((51, 161), 35., np.float32)
        gray[22:29] = 180.
        valid = np.ones_like(gray)
        enhanced = native.normalize_tile(gray, valid)[0]
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(enhanced)[0]
        prior = LineGeometry([0., 0.], [160., 0.], 6., 6.)
        options = dict(prior=prior, radius=25., along_start=0., tile_id=2,
                       collect_width_samples=False)
        records, count = native.sample_tile(gray, valid, lines, **options)
        matrix, matrix_count = native._sample_tile_matrix(gray, valid, lines, **options)
        self.assertEqual(matrix_count, count)
        self.assertEqual(matrix.shape, (len(records), 9))
        self.assertEqual(matrix.dtype, np.float64)
        self.assertTrue(matrix.flags.owndata)
        self.assertGreater(len(records), 5)
        for row, record in zip(matrix, records):
            self.assertEqual(row[:2].tobytes(), record['point'].tobytes())
            self.assertEqual(float(row[2]), record['along'])
            self.assertEqual(float(row[3]), record['offset'])
            self.assertEqual(float(row[4]), record['quality'])
            self.assertEqual(bool(row[8]), record['paired'])
        before = matrix.copy()
        gray.fill(35.25)
        self.assertIsNone(native._sample_tile_matrix(gray, valid, lines, **options))
        self.assertEqual(matrix.tobytes(), before.tobytes())
        with self.assertRaisesRegex(ValueError, 'collect_width_samples=False'):
            native._sample_tile_matrix(gray, valid, lines, **{**options, 'collect_width_samples': True})

    def test_live_matrix_matches_old_dictionary_path_with_and_without_uncertainty(self):
        for index, (offset, slope) in enumerate(((-4, 8.), (3, -12.), (0, 0.))):
            image, _, _ = horizontal_scene(offset=offset, slope=slope)
            prior = LineGeometry([20., 90.], [380., 90.], 6., 8.)
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[65:115, 140:180] = 255
            for uncertainty in (False, True):
                options = dict(backend='native', collect_width_samples=False,
                               compute_uncertainty=uncertainty, occlusion_mask=mask)
                with self.subTest(index=index, uncertainty=uncertainty):
                    actual = block_lsd.observe_full_line(image, prior, **options)
                    with patch.object(native, '_sample_tile_matrix', new=native.sample_tile):
                        expected = block_lsd.observe_full_line(image, prior, **options)
                    self.assert_observation_exact(expected, actual)

    def test_first_wins_ties_and_mixed_python_fallback_keep_identical_fit(self):
        image, _, _ = horizontal_scene()
        prior = LineGeometry([20., 90.], [380., 90.], 6., 6.)

        def candidates(as_matrix):
            def tile(_native, _gray, _valid, _detector, **options):
                tile_id, start = options['tile_id'], options['along_start']
                alongs = np.arange(start+8., min(prior.length, start+152.), 8.)
                rows, dictionaries = [], []
                for along in alongs:
                    for offset in ((1., -1.) if tile_id % 2 == 0 else (-1., 1.)):
                        point = prior.p0+along*prior.direction+offset*prior.normal
                        rows.append([*point, along, offset, .8, 6., 0., 0., 1.])
                        dictionaries.append(dict(point=point, along=float(along), offset=offset,
                            quality=.8, tile_id=tile_id, width_px=None, paired=True))
                # Alternate representation to exercise compact/native and
                # fallback dictionary samples in one globally sorted fit.
                records = np.array(rows, np.float64) if as_matrix and tile_id % 2 == 0 else dictionaries
                return records, 4, 2, 0., 100., 'ok', 0., None
            return tile

        options = dict(backend='native', collect_width_samples=False)
        with patch.object(block_lsd, '_native_tile', new=candidates(True)):
            actual = block_lsd.observe_full_line(image, prior, **options)
        with patch.object(block_lsd, '_native_tile', new=candidates(False)):
            expected = block_lsd.observe_full_line(image, prior, **options)
        self.assertGreater(actual.diagnostics['duplicate_samples_removed'], 0)
        self.assert_observation_exact(expected, actual)


if __name__ == '__main__':
    unittest.main()
