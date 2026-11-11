"""Optional callback-free alpha raster versus the unchanged public NumPy path."""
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
from white_line.protection import protection_alpha as reference_alpha


class NativeRasterFallbackTests(unittest.TestCase):
    def test_stateful_subclass_getters_are_untouched_before_numpy_fallback(self):
        from white_line.full_line import FullLineSegmenter

        class StatefulGeometry(LineGeometry):
            def __init__(self):
                self.reads = dict(length=0, direction=0, normal=0)
                super().__init__([5.125, 6.75], [72.5, 44.125], 3.75, 9.125)

            @property
            def length(self):
                self.reads['length'] += 1
                return 37.25+.125*self.reads['length']

            @property
            def direction(self):
                self.reads['direction'] += 1
                angle = .015*self.reads['direction']
                return np.array([np.cos(angle), np.sin(angle)])

            @property
            def normal(self):
                self.reads['normal'] += 1
                direction = self.direction
                return np.array([-direction[1], direction[0]])

        geometry, reference = StatefulGeometry(), StatefulGeometry()
        initial_reads = dict(geometry.reads)
        with patch.object(native, 'backend_status', side_effect=AssertionError('subclass needs no native load')):
            self.assertIsNone(native.protection_alpha((65, 97), geometry))
        self.assertEqual(geometry.reads, initial_reads)
        expected = reference_alpha((65, 97), reference)
        with FullLineSegmenter(estimate_motion=False, raster_backend='auto') as core:
            actual = core._raster((65, 97), geometry,
                                 dict(margin_px=.75, feather_px=1., end_margin_px=1.))
        self.assertEqual(actual.tobytes(), expected.tobytes())
        self.assertEqual(geometry.reads, reference.reads)

    def test_not_built_and_old_status_return_none_after_validation(self):
        geometry = LineGeometry([0., 0.], [10., 0.], 2., 3.)
        for status in ({'available': False, 'raster_available': False},
                       {'available': True, 'raster_available': False},
                       {'available': True}):
            with self.subTest(status=status), patch.object(native, 'backend_status', return_value=status):
                self.assertIsNone(native.protection_alpha((20, 30), geometry))

    def test_invalid_inputs_are_rejected_without_loading_or_allocating(self):
        geometry = LineGeometry([0., 0.], [10., 0.], 2., 3.)
        with patch.object(native, 'backend_status', side_effect=AssertionError('must validate first')):
            for shape in ((1,), (-1, 2), (2.5, 3), (True, 3), (2, 3, 4), None):
                with self.subTest(shape=shape), self.assertRaises(ValueError):
                    native.protection_alpha(shape, geometry)
            for margins in ({'margin_px': -1.}, {'feather_px': float('nan')},
                            {'end_margin_px': float('inf')}, {'margin_px': 'bad'}):
                with self.subTest(margins=margins), self.assertRaises(ValueError):
                    native.protection_alpha((20, 30), geometry, **margins)
            with self.assertRaises(ValueError):
                native.protection_alpha((20, 30), object())
            geometry.width1 = -1.
            with self.assertRaises(ValueError):
                native.protection_alpha((20, 30), geometry)

    def test_oversized_valid_shape_uses_fallback_without_native_load(self):
        geometry = LineGeometry([0., 0.], [10., 0.], 2., 3.)
        with patch.object(native, 'backend_status', side_effect=AssertionError('unsupported size')):
            self.assertIsNone(native.protection_alpha((2**31, 1), geometry))
            self.assertIsNone(native.protection_alpha((65536, 65536), geometry))

    def test_checked_abi1_library_without_new_symbol_keeps_evidence_available(self):
        class Function:
            def __init__(self, function):
                self.function, self.calls = function, 0

            def __call__(self, *args):
                self.calls += 1
                return self.function(*args)

        def normalize(gray, valid, count, threshold, arithmetic, output, dynamic):
            ctypes.memset(output, 7, count)
            dynamic._obj.value = 12.
            return 0

        library = SimpleNamespace(wl_abi_version=Function(lambda: 1),
            wl_workspace_elements=Function(lambda: 10240),
            wl_normalize=Function(normalize), wl_records=Function(lambda *args: 0))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root/'test.dll'
            binary.write_bytes(b'checked old ABI fixture, not a real executable')
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps(dict(schema='white-line-native-lsd-v1', abi=1,
                platform=native.sys.platform, machine=native.platform.machine(),
                source_sha256=native._sha256(native._SOURCE), binary=binary.name,
                binary_sha256=native._sha256(binary))), encoding='utf-8')
            with patch.object(native, '_DIRECTORY', root), patch.object(native, '_MANIFEST', manifest), \
                    patch.object(native, '_STATUS', None), patch.object(native, '_LIBRARY', None), \
                    patch.object(native.ctypes, 'CDLL', return_value=library):
                status = native.backend_status()
                self.assertTrue(status['available'])
                self.assertIs(status['raster_available'], False)
                enhanced, dynamic, reason = native.normalize_tile(
                    np.ones((8, 8), np.float32), np.ones((8, 8), np.float32))
                np.testing.assert_array_equal(enhanced, np.full((8, 8), 7, np.uint8))
                self.assertEqual((dynamic, reason), (12., 'ok'))
                self.assertEqual(library.wl_normalize.calls, 1)
                geometry = LineGeometry([0., 0.], [10., 0.], 2., 3.)
                self.assertIsNone(native.protection_alpha((20, 30), geometry))


@unittest.skipUnless(native.backend_status().get('raster_available', False),
                     'Optional native raster kernel not built')
class NativeRasterNumericalTests(unittest.TestCase):
    def assert_raster_exact(self, shape, geometry, **options):
        expected = reference_alpha(shape, geometry, **options)
        actual = native.protection_alpha(shape, geometry, **options)
        self.assertIsNotNone(actual)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_axes_diagonals_subpixel_boundaries_and_finite_ends(self):
        lines = [
            LineGeometry([1., 8.], [61., 8.], 4., 4.),
            LineGeometry([8., 1.], [8., 61.], 4., 4.),
            LineGeometry([-.5, -.5], [63.5, 63.5], .5, 10.5),
            LineGeometry([60.75, 5.25], [3.125, 50.875], 11.25, 2.75),
            LineGeometry([-30., 31.5], [90., 31.5], 4096., .5),
            LineGeometry([24.125, 24.25], [24.12501, 24.25002], .75, .875),
        ]
        for index, geometry in enumerate(lines):
            for feather in (0., .125, 1., 2.75):
                for margin in (0., .75):
                    with self.subTest(index=index, feather=feather, margin=margin):
                        self.assert_raster_exact((64, 65), geometry, feather_px=feather,
                                                 margin_px=margin, end_margin_px=.5)

    def test_randomized_directions_widths_origins_and_feathers(self):
        random = np.random.default_rng(20261030)
        for index in range(160):
            shape = (int(random.integers(1, 85)), int(random.integers(1, 113)))
            origin = random.uniform(-40., 120., 2)
            angle, length = random.uniform(-np.pi, np.pi), random.uniform(1., 250.)
            endpoint = origin + length*np.array([np.cos(angle), np.sin(angle)])
            widths = random.uniform(.5, 96., 2)
            geometry = LineGeometry(origin, endpoint, *widths)
            with self.subTest(index=index):
                self.assert_raster_exact(shape, geometry, margin_px=float(random.uniform(0., 2.)),
                    feather_px=0. if index % 7 == 0 else float(random.uniform(.01, 4.)),
                    end_margin_px=float(random.uniform(0., 3.)))

    def test_empty_shapes_and_translated_geometry_preserve_dtype_and_width_arithmetic(self):
        geometry = LineGeometry([12345.125, -2345.75], [12876.625, -2230.875], 4.125, 6.75)
        translated = geometry.translated(-12300, 2370)
        for shape in ((0, 0), (0, 31), (25, 0), (57, 111)):
            with self.subTest(shape=shape):
                self.assert_raster_exact(shape, translated)

    def test_result_storage_is_owned_and_repeated_calls_are_deterministic(self):
        geometry = LineGeometry([1.125, 4.75], [52.875, 40.25], 4.5, 6.125)
        first = native.protection_alpha((64, 64), geometry)
        expected = first.copy()
        second = native.protection_alpha((64, 64), geometry)
        self.assertFalse(np.shares_memory(first, second))
        second.fill(0.)
        self.assertEqual(first.tobytes(), expected.tobytes())

    def test_concrete_geometry_reuses_one_norm_without_changing_raster_bytes(self):
        geometry = LineGeometry([-11.125, 4.875], [85.625, 53.25], 3.75, 9.125)
        expected = reference_alpha((65, 97), geometry)
        with patch.object(native.np.linalg, 'norm', wraps=np.linalg.norm) as norm:
            actual = native.protection_alpha((65, 97), geometry)
        self.assertEqual(norm.call_count, 1)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_geometry_subclass_uses_original_numpy_fallback_without_property_reads(self):
        from white_line.full_line import FullLineSegmenter
        class CustomGeometry(LineGeometry):
            def __init__(self, *args):
                self.reads = dict(length=0, direction=0, normal=0)
                super().__init__(*args)

            @property
            def length(self):
                self.reads['length'] += 1
                return 37.25

            @property
            def direction(self):
                self.reads['direction'] += 1
                return np.array([.6, .8])

            @property
            def normal(self):
                self.reads['normal'] += 1
                return np.array([-.8, .6])

        arguments = ([5.125, 6.75], [72.5, 44.125], 3.75, 9.125)
        geometry, reference = CustomGeometry(*arguments), CustomGeometry(*arguments)
        initial_reads = dict(geometry.reads)
        self.assertIsNone(native.protection_alpha((65, 97), geometry))
        self.assertEqual(geometry.reads, initial_reads)
        expected = reference_alpha((65, 97), reference)
        with FullLineSegmenter(estimate_motion=False, raster_backend='auto') as core:
            actual = core._raster((65, 97), geometry,
                                 dict(margin_px=.75, feather_px=1., end_margin_px=1.))
        self.assertEqual(geometry.reads, reference.reads)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_simd_row_tails_and_one_ulp_core_and_feather_boundaries(self):
        # Widths straddle common vector/tail boundaries. Row 11 lies precisely
        # on a half-width=1 core edge for y=10, or halfway through feather for
        # y=9.5. Move the centre one representable double to either side.
        for columns in (7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129):
            for origin_y in (9.5, 10.):
                for y in (np.nextafter(origin_y, -np.inf), origin_y,
                          np.nextafter(origin_y, np.inf)):
                    geometry = LineGeometry([-1.25, y], [columns+.75, y],
                                            2., float(np.nextafter(2., np.inf)))
                    for feather in (0., 1.):
                        with self.subTest(columns=columns, origin_y=origin_y, y=y, feather=feather):
                            self.assert_raster_exact((17, columns), geometry, margin_px=0.,
                                                     feather_px=feather, end_margin_px=0.)

    def test_float32_alpha_rounding_midpoint_under_one_ulp_position_changes(self):
        # Find a distance whose alpha is near the midpoint between float32 .5
        # and its successor. One-ULP geometry changes can then flip the final
        # float32 rounding; they must survive optimization and row tails.
        following = float(np.nextafter(np.float32(.5), np.float32(1.)))
        midpoint = (.5+following)*.5
        low, high = .49, .51
        for _ in range(64):
            candidate = (low+high)*.5
            if 1.-candidate*candidate*(3.-2.*candidate) > midpoint:
                low = candidate
            else:
                high = candidate
        centre = 11.-(low+high)*.5  # At row 12, distance=12-centre-half_width.
        positions = [centre]
        left = right = centre
        for _ in range(4):
            left, right = np.nextafter(left, -np.inf), np.nextafter(right, np.inf)
            positions.extend((float(left), float(right)))
        for columns in (15, 16, 17, 63, 64, 65):
            for y in positions:
                for reversed_line in (False, True):
                    endpoints = [[-2.125, y], [columns+2.625, y]]
                    if reversed_line:
                        endpoints.reverse()
                    with self.subTest(columns=columns, y=y, reversed_line=reversed_line):
                        self.assert_raster_exact((17, columns), LineGeometry(*endpoints, 2., 2.),
                                                 margin_px=0., feather_px=1., end_margin_px=0.)

    def test_overflow_before_clip_falls_back_and_auto_preserves_numpy_error_policy(self):
        from white_line.full_line import FullLineSegmenter
        geometry = LineGeometry([1., 4.], [6., 4.], 2., 2.)
        options = dict(margin_px=.75, feather_px=float(np.nextafter(0., 1.)), end_margin_px=1.)
        self.assertIsNone(native.protection_alpha((8, 8), geometry, **options))
        with FullLineSegmenter(estimate_motion=False, raster_backend='auto') as core:
            with np.errstate(over='raise'):
                with self.assertRaises(FloatingPointError):
                    core._raster((8, 8), geometry, options)

    def test_large_width_and_margin_bounds_use_original_numpy_fallback(self):
        from white_line.full_line import FullLineSegmenter
        largest = np.finfo(np.float64).max
        # 2*max(width) is intentionally conservative: the original width
        # arithmetic is finite here, and the fallback must still be exact.
        geometry = LineGeometry([1., 4.], [6., 4.], largest*.75, largest*.75)
        options = dict(margin_px=.75, feather_px=1., end_margin_px=1.)
        with FullLineSegmenter(estimate_motion=False, raster_backend='auto') as core:
            with np.errstate(all='raise'):
                expected = reference_alpha((8, 8), geometry, **options)
                self.assertIsNone(native.protection_alpha((8, 8), geometry, **options))
                actual = core._raster((8, 8), geometry, options)
                self.assertEqual(actual.tobytes(), expected.tobytes())
            # Half-width plus this margin exceeds DBL_MAX. The preflight must
            # reject before pixel work; auto then preserves NumPy's exception.
            geometry = LineGeometry([1., 4.], [6., 4.], largest*.25, largest*.25)
            options['margin_px'] = largest*.9
            self.assertIsNone(native.protection_alpha((8, 8), geometry, **options))
            with np.errstate(over='raise'):
                with self.assertRaises(FloatingPointError):
                    reference_alpha((8, 8), geometry, **options)
                with self.assertRaises(FloatingPointError):
                    core._raster((8, 8), geometry, options)

    def test_sparse_normal_band_matches_full_raster_for_long_random_lines(self):
        random = np.random.default_rng(31320261030)
        for index in range(64):
            shape = (int(random.integers(23, 151)), int(random.integers(63, 258)))
            centre = np.array([shape[1]*.5, shape[0]*.5])+random.uniform(-15., 15., 2)
            angle, length = random.uniform(-np.pi, np.pi), random.uniform(500., 900000.)
            direction = np.array([np.cos(angle), np.sin(angle)])
            geometry = LineGeometry(centre-.7*length*direction, centre+.3*length*direction,
                                    *random.uniform(.01, 80., 2))
            with self.subTest(index=index):
                self.assert_raster_exact(shape, geometry, margin_px=float(random.uniform(0., 2.)),
                    feather_px=0. if index % 5 == 0 else float(random.uniform(.005, 3.)),
                    end_margin_px=float(random.uniform(0., 2.)))

    def test_sparse_band_far_endpoints_reversed_normals_and_near_horizontal_gate(self):
        shapes = ((65, 129), (127, 256))
        for shape in shapes:
            for endpoints in ([[-500000., -500000.], [1000., 1000.]],
                              [[-500000., -125000.], [1000., 250.]],
                              [[500000., -125000.], [-1000., 250.]]):
                for reverse in (False, True):
                    points = endpoints[::-1] if reverse else endpoints
                    with self.subTest(shape=shape, endpoints=endpoints, reverse=reverse):
                        self.assert_raster_exact(shape, LineGeometry(*points, .5, 11.25),
                                                 margin_px=.75, feather_px=.125, end_margin_px=1.)
            for nx in (1e-4*(1.-1e-9), np.nextafter(1e-4, 0.), 1e-4,
                       np.nextafter(1e-4, np.inf), 1e-4*(1.+1e-9)):
                for sign in (-1., 1.):
                    # direction_y/length controls normal_x. Include offsets
                    # wider than endpoint rounding as well as adjacent input
                    # doubles, so both full and sparse paths cross their gate.
                    dx = 900.
                    dy = sign*dx*nx/np.sqrt(1.-nx*nx)
                    geometry = LineGeometry([-100., 31.125], [800., 31.125+dy], 3.25, 7.75)
                    with self.subTest(shape=shape, nx=nx, sign=sign):
                        self.assert_raster_exact(shape, geometry, margin_px=0., feather_px=1.,
                                                 end_margin_px=.75)

    def test_sparse_domain_limits_retain_full_loop_for_large_valid_values(self):
        outside = float(np.nextafter(1e6, np.inf))
        cases = [
            (LineGeometry([1., 12.], [120., 35.], outside, outside), {}),
            (LineGeometry([outside, 12.], [outside+100., 35.], 3., 6.), {}),
            (LineGeometry([1., 12.], [1.+outside, 12.], 3., 6.), {}),
            (LineGeometry([1., 12.], [120., 35.], 3., 6.), dict(margin_px=outside)),
            (LineGeometry([1., 12.], [120., 35.], 3., 6.), dict(feather_px=outside)),
        ]
        for geometry, overrides in cases:
            options = dict(margin_px=.75, feather_px=1., end_margin_px=1.)
            options.update(overrides)
            with self.subTest(overrides=overrides, p0=geometry.p0.tolist()):
                self.assert_raster_exact((65, 129), geometry, **options)


if __name__ == '__main__':
    unittest.main()
