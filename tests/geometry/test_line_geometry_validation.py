"""Constructor validation and ownership match the frozen pre-optimization class."""
import unittest

import numpy as np

from white_line.baselines.weak_v3.observations import LineGeometry as FrozenGeometry
from white_line.observations import LineGeometry


class LineGeometryValidationTests(unittest.TestCase):
    def compare(self, p0, p1, width0=4., width1=5.):
        outcomes = []
        for constructor in (FrozenGeometry, LineGeometry):
            try:
                with np.errstate(all='ignore'):
                    outcomes.append((constructor(p0, p1, width0, width1), None))
            except Exception as error:
                outcomes.append((None, (type(error), str(error))))
        original, expected_error = outcomes[0]
        actual, actual_error = outcomes[1]
        self.assertEqual(expected_error, actual_error)
        if expected_error is None:
            for name in ('p0', 'p1'):
                before, after = getattr(original, name), getattr(actual, name)
                self.assertEqual(before.dtype, after.dtype)
                self.assertEqual(before.shape, after.shape)
                self.assertEqual(before.tobytes(), after.tobytes())
                self.assertEqual(before.flags.owndata, after.flags.owndata)
                self.assertEqual(before.flags.writeable, after.flags.writeable)
            self.assertEqual(np.asarray([original.width0, original.width1]).tobytes(),
                             np.asarray([actual.width0, actual.width1]).tobytes())
        return actual

    def test_valid_shape_conversions_and_float_values_match_frozen_bytes(self):
        for p0, p1 in (([0., -0.], [1., 4.]), ([[1., 2.]], [[4.], [6.]]),
                       (np.array([2, 4], np.int32), np.array([5., 9.], np.float32)),
                       (np.arange(8, dtype=np.float64)[1:5:2], [14., 15.]),
                       ([-1e308, 1e308], [1e308, -1e308])):
            self.compare(p0, p1, np.float32(4.125), np.float64(7.25))
        rng = np.random.default_rng(43611)
        for _ in range(20):
            self.compare(rng.uniform(-1e4, 1e4, 2), rng.uniform(-1e4, 1e4, 2),
                         *rng.uniform(1e-8, 20., 2))

    def test_nonfinite_coordinates_widths_and_original_shape_errors_match(self):
        for nonfinite in (float('nan'), float('inf'), -float('inf')):
            for position in range(6):
                values = [0., 1., 3., 4., 5., 6.]
                values[position] = nonfinite
                with self.subTest(position=position, value=nonfinite):
                    self.compare(values[:2], values[2:4], *values[4:])
        for p0, p1, width0, width1 in (([0., 0.], [0., 0.], 4., 5.),
                                      ([0.], [1., 2.], 4., 5.),
                                      ([0., 1., 2.], [1., 2.], 4., 5.),
                                      ([0., 0.], [1., 2.], 0., 5.),
                                      ([0., 0.], [1., 2.], 4., -.1),
                                      ([0., 0.], [1., 2.], None, 5.)):
            self.compare(p0, p1, width0, width1)

    def test_original_length_threshold_and_array_ownership_are_preserved(self):
        for distance in (np.nextafter(1e-6, 0.), 1e-6, np.nextafter(1e-6, np.inf)):
            self.compare([0., 0.], [distance, 0.])
        p0, p1 = np.array([1., 2.]), np.array([4., 6.])
        p0.setflags(write=False)
        result = self.compare(p0, p1)
        p1[:] = 99.
        np.testing.assert_array_equal(result.p1, [4., 6.])
        self.assertTrue(result.p0.flags.writeable)

    def test_widths_at_subclass_preserves_custom_direction(self):
        def custom_geometry(base):
            class CustomGeometry(base):
                @property
                def direction(self):
                    return np.array([0., 1.])

                @property
                def length(self):
                    return 10.
            return CustomGeometry
        expected = custom_geometry(FrozenGeometry)([0., 0.], [100., 0.], 2., 6.)
        actual = custom_geometry(LineGeometry)([0., 0.], [100., 0.], 2., 6.)
        points = np.array([[0., 0.], [0., 5.], [0., 10.]])
        self.assertEqual(expected.widths_at(points).tobytes(), actual.widths_at(points).tobytes())
        np.testing.assert_array_equal(actual.widths_at(points), [2., 4., 6.])

    def test_widths_at_subclass_preserves_getter_counts_and_evaluation_order(self):
        def custom_geometry(base):
            class CustomGeometry(base):
                def __init__(self, *args):
                    self.reads = []
                    super().__init__(*args)

                @property
                def direction(self):
                    self.reads.append('direction')
                    return np.array([.6, .8])

                @property
                def length(self):
                    self.reads.append('length')
                    return 37.25
            return CustomGeometry

        class Points:
            def __init__(self, reads):
                self.reads = reads

            def __array__(self, dtype=None, copy=None):
                self.reads.append('points')
                return np.array([[5., 8.], [12., 16.]], dtype=dtype)

        original = custom_geometry(FrozenGeometry)([1., 2.], [70., 40.], 2., 7.)
        current = custom_geometry(LineGeometry)([1., 2.], [70., 40.], 2., 7.)
        original.reads.clear()
        current.reads.clear()
        expected = original.widths_at(Points(original.reads))
        actual = current.widths_at(Points(current.reads))
        self.assertEqual(expected.tobytes(), actual.tobytes())
        self.assertEqual(original.reads, ['points', 'direction', 'length'])
        self.assertEqual(current.reads, original.reads)

    def test_transformed_subclass_preserves_two_stateful_normal_reads_and_order(self):
        def custom_geometry(base):
            class CustomGeometry(base):
                def __init__(self, *args):
                    self.reads = []
                    self.normal_count = 0
                    super().__init__(*args)

                @property
                def normal(self):
                    self.normal_count += 1
                    self.reads.append(f'normal:{self.normal_count}')
                    return np.array([-.1*self.normal_count, 1.+.1*self.normal_count])
            return CustomGeometry

        class Matrix:
            def __init__(self, values, reads):
                self.values, self.reads = values, reads

            def __array__(self, dtype=None, copy=None):
                self.reads.append('matrix')
                return np.array(self.values, dtype=dtype)

        for values in ([[1., 0., 3.], [0., 1., -2.]],
                       [[1.1, .05, 3.], [-.03, .9, -2.], [1e-4, 2e-4, 1.]]):
            original = custom_geometry(FrozenGeometry)([1., 2.], [70., 40.], 2., 7.)
            current = custom_geometry(LineGeometry)([1., 2.], [70., 40.], 2., 7.)
            expected = original.transformed(Matrix(values, original.reads))
            actual = current.transformed(Matrix(values, current.reads))
            self.assertEqual(original.reads, ['matrix', 'normal:1', 'normal:2'])
            self.assertEqual(current.reads, original.reads)
            self.assertEqual(expected.p0.tobytes(), actual.p0.tobytes())
            self.assertEqual(expected.p1.tobytes(), actual.p1.tobytes())
            self.assertEqual(np.asarray([expected.width0, expected.width1]).tobytes(),
                             np.asarray([actual.width0, actual.width1]).tobytes())


if __name__ == '__main__':
    unittest.main()
