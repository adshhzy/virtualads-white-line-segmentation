"""Finite strict support, inward AA and the optional ABI-1 strict raster."""
import ctypes
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from white_line import _native_lsd as native
from white_line.observations import LineGeometry
from white_line.protection import protection_alpha
from white_line.baselines.protection_v1.protection import protection_alpha as frozen_expanded


STRICT = dict(policy='strict', margin_px=0., feather_px=0., end_margin_px=0.)


def polygon_support(shape, geometry):
    """Independent half-plane membership of the finite paint quadrilateral."""
    normal = geometry.normal
    corners = np.array([
        geometry.p0 + .5 * geometry.width0 * normal,
        geometry.p1 + .5 * geometry.width1 * normal,
        geometry.p1 - .5 * geometry.width1 * normal,
        geometry.p0 - .5 * geometry.width0 * normal,
    ])
    yy, xx = np.indices(shape, dtype=np.float64)
    crosses = []
    for point, end in zip(corners, np.roll(corners, -1, axis=0)):
        delta = end - point
        crosses.append(delta[0] * (yy-point[1]) - delta[1] * (xx-point[0]))
    crosses = np.stack(crosses)
    return np.all(crosses >= -1e-9, axis=0) | np.all(crosses <= 1e-9, axis=0)


class StrictProtectionGeometryTests(unittest.TestCase):
    def test_inside_antialias_does_not_add_margin_or_extend_ends(self):
        geometry = LineGeometry([10.75, 3.75], [10.75, 14.25], 4., 4.)
        alpha = protection_alpha((19, 23), geometry, inside_feather_px=.5, **STRICT)
        self.assertEqual(alpha.dtype, np.float32)
        self.assertEqual(alpha[8, 8], 0.)
        self.assertEqual(alpha[8, 9], .5)
        self.assertEqual(alpha[8, 10], 1.)
        self.assertEqual(alpha[3, 10], 0.)
        self.assertEqual(alpha[4, 10], .5)
        self.assertEqual(alpha[14, 10], .5)
        self.assertEqual(alpha[15, 10], 0.)
        self.assertTrue(np.all(alpha[~polygon_support(alpha.shape, geometry)] == 0))

    def test_exact_boundary_zero_with_inside_aa_and_closed_when_hard(self):
        geometry = LineGeometry([10., 4.], [10., 14.], 4., 4.)
        soft = protection_alpha((19, 23), geometry, **STRICT)
        hard = protection_alpha((19, 23), geometry, inside_feather_px=0., **STRICT)
        self.assertEqual(soft[8, 8], 0.)
        self.assertEqual(soft[4, 10], 0.)
        self.assertEqual(hard[8, 8], 1.)
        self.assertEqual(hard[4, 10], 1.)
        self.assertEqual(hard[8, 7], 0.)
        np.testing.assert_array_equal(hard, polygon_support(hard.shape, geometry))

    def test_diagonal_tapered_reversed_and_offscreen_support(self):
        geometries = [
            LineGeometry([2.125, 5.75], [54.625, 34.125], 2.75, 9.5),
            LineGeometry([54.625, 34.125], [2.125, 5.75], 9.5, 2.75),
            LineGeometry([-30.125, 6.875], [90.25, 32.625], 1.125, 11.25),
            LineGeometry([7.75, -12.5], [18.25, 85.625], 6.5, 1.75),
        ]
        for geometry in geometries:
            with self.subTest(geometry=geometry.to_dict()):
                alpha = protection_alpha((45, 63), geometry, inside_feather_px=.7, **STRICT)
                self.assertGreater(np.count_nonzero(alpha), 0)
                self.assertTrue(np.all(alpha[~polygon_support(alpha.shape, geometry)] == 0))
                self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))

    def test_thin_and_short_lines_keep_their_true_geometry(self):
        thin = LineGeometry([10., 3.], [10., 15.], .25, .25)
        short = LineGeometry([4.875, 9.], [5.125, 9.], 4., 4.)
        for geometry, location in ((thin, (8, 10)), (short, (9, 5))):
            with self.subTest(geometry=geometry.to_dict()):
                before = geometry.to_dict()
                alpha = protection_alpha((19, 23), geometry, **STRICT)
                self.assertEqual(alpha[location], .15625)
                self.assertLess(alpha.max(), 1.)
                self.assertTrue(np.all(alpha[~polygon_support(alpha.shape, geometry)] == 0))
                self.assertEqual(geometry.to_dict(), before)

    def test_expanded_default_keeps_frozen_raster_bytes(self):
        geometry = LineGeometry([5.125, -3.75], [31.25, 43.625], 2.5, 8.75)
        expected = frozen_expanded((40, 49), geometry)
        actual = protection_alpha((40, 49), geometry)
        self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(actual.tobytes(), protection_alpha((40, 49), geometry,
                         policy='expanded').tobytes())
        strict = protection_alpha((40, 49), geometry, **STRICT)
        self.assertGreater(np.count_nonzero(actual[~polygon_support(actual.shape, geometry)]), 0)
        self.assertEqual(np.count_nonzero(strict[~polygon_support(strict.shape, geometry)]), 0)

    def test_strict_rejects_all_outer_expansion_and_invalid_inside_options(self):
        geometry = LineGeometry([2., 4.], [20., 12.], 4., 6.)
        with patch.object(native, 'backend_status', side_effect=AssertionError('validate before load')):
            for function in (protection_alpha, native.protection_alpha):
                for key in ('margin_px', 'feather_px', 'end_margin_px'):
                    options = dict(STRICT)
                    options[key] = .01
                    with self.subTest(function=function.__module__, key=key), self.assertRaises(ValueError):
                        function((20, 30), geometry, **options)
                for value in (-.1, float('nan'), float('inf'), 'bad'):
                    with self.subTest(function=function.__module__, value=value), self.assertRaises(ValueError):
                        function((20, 30), geometry, inside_feather_px=value, **STRICT)
                with self.assertRaises(ValueError):
                    function((20, 30), geometry, policy='unknown')


class StrictRasterFallbackTests(unittest.TestCase):
    def test_old_status_never_routes_strict_to_expanded_kernel(self):
        geometry = LineGeometry([2., 4.], [20., 12.], 4., 6.)
        old = SimpleNamespace(wl_protection_alpha=lambda *args: self.fail('wrong expanded kernel'))
        with patch.object(native, 'backend_status', return_value=dict(available=True, raster_available=True)), \
                patch.object(native, '_LIBRARY', old):
            self.assertIsNone(native.protection_alpha((20, 30), geometry, **STRICT))

    def test_old_abi1_library_retains_expanded_capability_without_strict_symbol(self):
        class Function:
            def __init__(self, function):
                self.function, self.calls = function, 0

            def __call__(self, *args):
                self.calls += 1
                return self.function(*args)

        def expanded(rows, columns, options, output):
            ctypes.memset(output, 0, rows*columns*4)
            return 0

        library = SimpleNamespace(wl_abi_version=Function(lambda: 1),
            wl_workspace_elements=Function(lambda: 10240),
            wl_normalize=Function(lambda *args: 0), wl_records=Function(lambda *args: 0),
            wl_protection_alpha=Function(expanded))
        geometry = LineGeometry([2., 4.], [20., 12.], 4., 6.)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            binary, manifest = root/'old.dll', root/'manifest.json'
            binary.write_bytes(b'old ABI fixture, not an executable')
            metadata = dict(schema='white-line-native-lsd-v1', abi=1,
                platform=native.sys.platform, machine=native.platform.machine(),
                source_sha256=native._sha256(native._SOURCE), binary=binary.name,
                binary_sha256=native._sha256(binary))
            manifest.write_text(json.dumps(metadata), encoding='utf-8')
            with patch.object(native, '_DIRECTORY', root), patch.object(native, '_MANIFEST', manifest), \
                    patch.object(native, '_STATUS', None), patch.object(native, '_LIBRARY', None), \
                    patch.object(native.ctypes, 'CDLL', return_value=library):
                status = native.backend_status()
                self.assertTrue(status['available'])
                self.assertTrue(status['raster_available'])
                self.assertFalse(status['strict_raster_available'])
                self.assertIsNone(native.protection_alpha((20, 30), geometry, **STRICT))
                self.assertEqual(library.wl_protection_alpha.calls, 0)
                self.assertIsNotNone(native.protection_alpha((20, 30), geometry))
                self.assertEqual(library.wl_protection_alpha.calls, 1)
            metadata['source_sha256'] = '0'*64
            manifest.write_text(json.dumps(metadata), encoding='utf-8')
            with patch.object(native, '_DIRECTORY', root), patch.object(native, '_MANIFEST', manifest), \
                    patch.object(native, '_STATUS', None), patch.object(native, '_LIBRARY', None), \
                    patch.object(native.ctypes, 'CDLL', side_effect=AssertionError('hash gate first')):
                status = native.backend_status()
                self.assertFalse(status['available'])
                self.assertIn('source differs', status['reason'])


@unittest.skipUnless(native.backend_status().get('strict_raster_available', False),
                     'Optional strict native raster not built')
class StrictNativeRasterNumericalTests(unittest.TestCase):
    def test_axes_tapered_short_and_random_geometry_are_byte_exact(self):
        random = np.random.default_rng(20261111)
        geometries = [LineGeometry([10., 4.], [10., 14.], 4., 4.),
                      LineGeometry([3., 9.], [28., 9.], .25, .25),
                      LineGeometry([4.875, 9.], [5.125, 9.], 4., 4.),
                      LineGeometry([42.75, 5.125], [-7.25, 31.5], 11.25, .375)]
        for _ in range(48):
            start = random.uniform(-40., 80., 2)
            angle, length = random.uniform(-np.pi, np.pi), random.uniform(.01, 200.)
            end = start+length*np.array([np.cos(angle), np.sin(angle)])
            geometries.append(LineGeometry(start, end, *random.uniform(.01, 18., 2)))
        for index, geometry in enumerate(geometries):
            for feather in (0., .125, .5, 1.25):
                with self.subTest(index=index, inside_feather_px=feather):
                    options = dict(STRICT, inside_feather_px=feather)
                    expected = protection_alpha((43, 59), geometry, **options)
                    actual = native.protection_alpha((43, 59), geometry, **options)
                    self.assertIsNotNone(actual)
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                    self.assertTrue(np.all(actual[~polygon_support(actual.shape, geometry)] == 0))

    def test_translated_roi_owned_results_and_empty_shapes(self):
        geometry = LineGeometry([1007.125, 2010.25], [1043.5, 2027.75], 3.25, 7.75)
        local = geometry.translated(-1000, -2000)
        for shape in ((0, 0), (0, 31), (25, 0), (41, 57)):
            with self.subTest(shape=shape):
                expected = protection_alpha(shape, local, **STRICT)
                first = native.protection_alpha(shape, local, **STRICT)
                self.assertIsNotNone(first)
                snapshot = first.copy()
                self.assertEqual(first.tobytes(), expected.tobytes())
                second = native.protection_alpha(shape, local, **STRICT)
                self.assertFalse(np.shares_memory(first, second))
                self.assertEqual(first.tobytes(), snapshot.tobytes())


if __name__ == '__main__':
    unittest.main()
