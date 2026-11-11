"""Optional C evidence compared with the unchanged Python tile protocol."""
import math
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line import _native_lsd as native
from white_line import block_lsd as python
from white_line.observations import LineGeometry


class CaptureDetector:
    def __init__(self, detector=None, lines=None):
        self.detector, self.lines = detector, lines

    def detect(self, image):
        self.input = image.copy()
        if self.detector is not None:
            detected = self.detector.detect(image)
            self.lines = detected[0]
        return self.lines, None, None, None


def python_records(gray, valid, lines, prior, options):
    detector = CaptureDetector(lines=lines)
    edges, _, _, _, _ = python._lsd_edges(gray, valid, detector,
        angle_tangent=math.tan(math.radians(options['max_angle_deg'])),
        min_length=options['min_segment_length'], min_edge_contrast=options['min_edge_contrast'],
        sample_spacing=options['sample_spacing'])
    basis = prior.direction, prior.normal, prior.length
    records = []
    common = dict(prior=prior, radius=options['radius'], along_start=options['along_start'],
        tile_id=options['tile_id'], sample_spacing=options['sample_spacing'],
        min_contrast=options['min_contrast'], basis=basis)
    for first in edges:
        if first['polarity'] != 1:
            continue
        for second in edges:
            if second['polarity'] == -1:
                records.extend(python._pair_samples(gray, valid, first, second, **common,
                    search_radius=options['search_radius'], max_pair_width=options['max_pair_width'],
                    min_pair_overlap=options['min_pair_overlap']))
    paired = {int(math.floor((r['along'] - options['bin_origin']) / options['sample_spacing']))
              for r in records}
    for edge in edges:
        records.extend(python._single_samples(gray, valid, edge, **common,
            single_edge_max_offset=options['single_edge_max_offset'], covered_bins=paired,
            bin_origin=options['bin_origin']))
    return records, len(edges)


class NativeLoaderTests(unittest.TestCase):
    def test_missing_build_and_stale_artifacts_never_load_a_library(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / 'manifest.json'
            binary_path = root / 'test.dll'
            binary_path.write_bytes(b'not executable test content')
            source_sha = native._sha256(native._SOURCE)
            base = dict(schema='white-line-native-lsd-v1', abi=1,
                platform=native.sys.platform, machine=native.platform.machine(),
                source_sha256=source_sha, binary=binary_path.name,
                binary_sha256=native._sha256(binary_path))
            cases = [
                (None, 'not_built'),
                ({**base, 'source_sha256': '0' * 64}, 'native source differs'),
                ({**base, 'binary_sha256': '0' * 64}, 'native binary SHA differs'),
                ({**base, 'binary': '../escape.dll'}, 'invalid binary path'),
                ({**base, 'abi': 999}, 'unsupported build manifest'),
            ]
            for manifest, reason in cases:
                with self.subTest(reason=reason):
                    if manifest is not None:
                        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
                    with patch.object(native, '_DIRECTORY', root), patch.object(native, '_MANIFEST', manifest_path), \
                            patch.object(native, '_STATUS', None), patch.object(native, '_LIBRARY', None), \
                            patch.object(native.ctypes, 'CDLL', side_effect=AssertionError('must not load')):
                        status = native.backend_status()
                    self.assertFalse(status['available'])
                    self.assertIn(reason, status['reason'])


@unittest.skipUnless(native.backend_status()['available'], 'Optional native kernel not built')
class NativeLSDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def assert_records_equal(self, current, reference):
        self.assertEqual(len(current), len(reference))
        for index, (a, b) in enumerate(zip(current, reference)):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                if isinstance(a[key], np.ndarray):
                    np.testing.assert_array_equal(a[key], b[key], err_msg=f'{index}: {key}')
                else:
                    self.assertEqual(a[key], b[key], f'{index}: {key}')

    def test_normalization_preserves_opencv_input_bytes_and_early_reasons(self):
        rng = np.random.default_rng(4417)
        for index in range(90):
            shape = (25 + index % 31, 32 + index % 130)
            gray = rng.integers(index % 40, 256 - index % 60, shape, dtype=np.uint8).astype(np.float32)
            valid = (rng.random(shape) > (index % 4) * .18).astype(np.float32)
            if index % 11 == 0:
                valid.fill(0)
                valid.ravel()[:index % 32] = 1
            if index % 13 == 0:
                gray.fill(75.)
            detector = CaptureDetector()
            _, _, _, dynamic, reason = python._lsd_edges(gray, valid, detector,
                angle_tangent=.1, min_length=18., min_edge_contrast=3., sample_spacing=8.)
            result = native.normalize_tile(gray, valid)
            self.assertIsNotNone(result)
            enhanced, actual_dynamic, actual_reason = result
            self.assertEqual(actual_dynamic, dynamic)
            if reason in ('insufficient_local_contrast', 'insufficient_observed_pixels'):
                self.assertEqual(actual_reason, reason)
                self.assertIsNone(enhanced)
            else:
                self.assertEqual(actual_reason, 'ok')
                np.testing.assert_array_equal(enhanced, detector.input)

    def test_actual_lsd_record_order_and_values_match_python(self):
        rng = np.random.default_rng(12719)
        prior = LineGeometry([12.35, -22.17], [143.75, 573.29], 5., 9.)
        options = dict(radius=30., along_start=109.125, tile_id=2, sample_spacing=8.,
            search_radius=16., min_contrast=6., max_pair_width=64., min_pair_overlap=24.,
            min_segment_length=18., max_angle_deg=8., min_edge_contrast=3.,
            single_edge_max_offset=3., bin_origin=101.375)
        accepted = 0
        for index in range(60):
            gray = rng.integers(25, 55, (61, 161), dtype=np.uint8)
            slope = (index % 9 - 4) * .9
            cv2.line(gray, (2, 27 + index % 6), (158, round(27 + index % 6 + slope)),
                100 + index % 150, 3 + index % 8)
            if index % 3 == 0:
                gray[35:] = 170
            valid = np.ones(gray.shape, np.float32)
            if index % 4:
                valid[15:45, 61:69 + index % 11] = 0
            gray = gray.astype(np.float32)
            detector = CaptureDetector(cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD))
            python._lsd_edges(gray, valid, detector, angle_tangent=.15,
                min_length=18., min_edge_contrast=3., sample_spacing=8.)
            lines = detector.lines
            if lines is None:
                continue
            expected, edges = python_records(gray, valid, lines, prior, options)
            actual, actual_edges = native.sample_tile(gray, valid, lines, prior=prior, **options)
            with self.subTest(index=index):
                self.assertEqual(actual_edges, edges)
                self.assert_records_equal(actual, expected)
            accepted += len(actual)
        self.assertGreater(accepted, 300)

    def test_nonintegral_tiles_require_general_python_fallback(self):
        gray = np.full((51, 161), 30.25, np.float32)
        valid = np.ones(gray.shape, np.float32)
        self.assertIsNone(native.normalize_tile(gray, valid))
        prior = LineGeometry([0., 0.], [160., 0.], 6., 6.)
        self.assertIsNone(native.sample_tile(gray, valid, np.empty((0, 4)), prior=prior,
            radius=25., along_start=0., tile_id=0))

    def test_nonfinite_and_extreme_detector_coordinates_are_bounded(self):
        gray = np.full((51, 161), 35., np.float32)
        valid = np.ones_like(gray)
        prior = LineGeometry([0., 0.], [160., 0.], 6., 6.)
        common = dict(prior=prior, radius=25., along_start=0., tile_id=0)
        records, edges = native.sample_tile(gray, valid,
            [[float('nan'), 0., 150., 0.], [0., 0., float('inf'), 0.]], **common)
        self.assertEqual((records, edges), ([], 0))
        # Unsupported spans return to the checked Python path before any C
        # float-to-int sample-count conversion or coordinate map allocation.
        self.assertIsNone(native.sample_tile(gray, valid, [[-1e308, 0., 1e308, 0.]], **common))
        self.assertIsNone(native.sample_tile(gray, valid, [[0., 0., 1e10, 0.]], **common))

    def test_interpolation_callback_exception_propagates_after_c_returns(self):
        gray = np.full((51, 161), 35., np.float32)
        valid = np.ones_like(gray)
        prior = LineGeometry([0., 0.], [160., 0.], 6., 6.)
        with patch.object(native.cv2, 'remap', side_effect=ValueError('test callback failure')):
            with self.assertRaisesRegex(RuntimeError, 'interpolation callback failed') as raised:
                native.sample_tile(gray, valid, [[2., 24., 158., 24.]], prior=prior,
                    radius=25., along_start=0., tile_id=0)
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertEqual(str(raised.exception.__cause__), 'test callback failure')

    def test_records_own_values_after_borrowed_callback_buffers_are_released(self):
        # Strided inputs require owned contiguous temporaries at the C boundary.
        # Returned values must survive both those temporaries and C Scratch.
        gray = np.full((51, 322), 35., np.float32)[:, ::2]
        gray[22:29] = 180.
        valid = np.ones((51, 322), np.float32)[:, ::2]
        enhanced = native.normalize_tile(gray, valid)[0]
        lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(enhanced)[0]
        prior = LineGeometry([0., 0.], [160., 0.], 6., 6.)
        options = dict(prior=prior, radius=25., along_start=0., tile_id=0)
        first, _ = native.sample_tile(gray, valid, lines, **options)
        self.assertGreater(len(first), 2)
        snapshots = [{key: value.copy() if isinstance(value, np.ndarray) else value
                      for key, value in record.items()} for record in first]
        gray.fill(40.)
        native.sample_tile(gray, valid, lines, **options)
        self.assert_records_equal(first, snapshots)
        first[0]['point'][:] += 100.
        np.testing.assert_array_equal(first[1]['point'], snapshots[1]['point'])
        if first[0]['paired'] and first[1]['paired']:
            first[0]['normal'][:] = 0.
            np.testing.assert_array_equal(first[1]['normal'], snapshots[1]['normal'])


if __name__ == '__main__':
    unittest.main()
