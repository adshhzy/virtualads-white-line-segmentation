import copy
import unittest

import numpy as np

from white_line.projected_regions import REGION_IDS
from white_line.width_calibration import MatchWidthCalibrator


class MatchWidthCalibrationTests(unittest.TestCase):
    def _complete(self, calibrator, width=.12):
        for key in REGION_IDS:
            for index in range(calibrator.min_frames):
                calibrator.add_frame(key, ("shot", index), [width - .001, width, width + .001])
        return calibrator

    def test_samples_are_pooled_per_frame_not_counted_as_independent_frames(self):
        calibrator = MatchWidthCalibrator(min_frames=3)
        key = REGION_IDS[0]
        calibrator.add_frame(key, 0, np.full(10000, .17))
        calibrator.add_frame(key, 1, [.10, .10])
        calibrator.add_frame(key, 2, [.10, .10])
        profile = calibrator.freeze(.12)
        self.assertAlmostEqual(profile["widths_world"][key], .10)
        self.assertEqual(profile["records"][key]["accepted_frames"], 3)
        self.assertEqual(profile["records"][key]["accepted_edge_pairs"], 10004)

    def test_one_dense_frame_needs_explicit_fallback(self):
        calibrator = MatchWidthCalibrator()
        calibrator.add_frame(REGION_IDS[0], ("shot", 0), np.full(10000, .12))
        with self.assertRaisesRegex(ValueError, "explicit fallback"):
            calibrator.freeze()
        self.assertFalse(calibrator.frozen)
        profile = calibrator.freeze(.11)
        self.assertEqual(profile["records"][REGION_IDS[0]]["source"], "explicit_fallback")
        self.assertEqual(profile["widths_world"][REGION_IDS[0]], .11)

    def test_duplicate_frame_is_rejected_without_increasing_confidence(self):
        calibrator = MatchWidthCalibrator()
        calibrator.add_frame(REGION_IDS[0], ("shot", 4), [.11, .11, .11])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            calibrator.add_frame(REGION_IDS[0], ("shot", 4), [.15] * 200)
        profile = calibrator.freeze(.12)
        record = profile["records"][REGION_IDS[0]]
        self.assertEqual(record["accepted_frames"], 1)
        self.assertEqual(record["accepted_edge_pairs"], 3)
        self.assertAlmostEqual(record["observed_median"], .11)

    def test_bad_samples_are_filtered_and_invalid_weights_do_not_add_frame(self):
        calibrator = MatchWidthCalibrator()
        rejected = calibrator.add_frame(REGION_IDS[0], 0, [np.nan, .001, 2., .12])
        self.assertFalse(rejected["accepted"])
        with self.assertRaises(ValueError):
            calibrator.add_frame(REGION_IDS[0], 1, [.11, .12], [1., np.inf])
        with self.assertRaises(ValueError):
            calibrator.add_frame(REGION_IDS[0], 1, [[.11, .12]])
        result = calibrator.add_frame(REGION_IDS[0], 1, [.12, .12, .17], [1., 1., 0.])
        self.assertTrue(result["accepted"])
        self.assertEqual(result["samples"], 2)
        profile = calibrator.freeze(.12)
        self.assertEqual(profile["records"][REGION_IDS[0]]["accepted_frames"], 1)

    def test_unstable_frame_and_unstable_sequence_are_not_silent_estimates(self):
        calibrator = MatchWidthCalibrator()
        record = calibrator.add_frame(REGION_IDS[0], 0, [.04, .10, .18])
        self.assertFalse(record["accepted"])
        self.assertEqual(record["reason"], "inconsistent_within_frame_width")
        for index, width in enumerate((.05, .10, .17)):
            calibrator.add_frame(REGION_IDS[0], index + 1, [width, width])
        profile = calibrator.freeze(.12)
        self.assertEqual(profile["records"][REGION_IDS[0]]["source"], "explicit_fallback")
        self.assertGreater(profile["records"][REGION_IDS[0]]["relative_mad"], .18)

    def test_freeze_is_explicit_and_prevents_live_feedback(self):
        calibrator = self._complete(MatchWidthCalibrator(match_id="match-a"))
        profile = calibrator.freeze()
        self.assertTrue(calibrator.frozen)
        self.assertTrue(all(row["source"] == "estimated" for row in profile["records"].values()))
        with self.assertRaises(RuntimeError):
            calibrator.add_frame(REGION_IDS[0], ("live", 10), [.17, .17])
        self.assertEqual(profile, calibrator.freeze(.16))

    def test_profile_exports_and_imports_are_deeply_owned(self):
        calibrator = self._complete(MatchWidthCalibrator())
        expected = calibrator.freeze()
        exported = calibrator.profile
        exported["widths_world"][REGION_IDS[0]] = .17
        exported["records"][REGION_IDS[0]]["frame_estimates"][0]["width_world"] = .17
        self.assertEqual(calibrator.profile, expected)
        imported = MatchWidthCalibrator.from_profile(expected)
        expected["widths_world"][REGION_IDS[0]] = .16
        expected["records"][REGION_IDS[0]]["frame_estimates"][0]["width_world"] = .16
        self.assertAlmostEqual(imported.profile["widths_world"][REGION_IDS[0]], .12)
        self.assertAlmostEqual(imported.profile["records"][REGION_IDS[0]]["frame_estimates"][0]["width_world"], .12)

    def test_units_are_declared_not_falsely_recovered_metres(self):
        calibrator = MatchWidthCalibrator(coordinate_units="normalized_pitch_chart")
        profile = calibrator.freeze(.12)
        self.assertIsNone(profile["widths_m"])
        self.assertEqual(profile["coordinate_units"], "normalized_pitch_chart")
        reconstructed = MatchWidthCalibrator.from_profile(profile)
        self.assertIsNone(reconstructed.profile["widths_m"])

    def test_partial_fallback_must_cover_only_missing_lines(self):
        calibrator = MatchWidthCalibrator()
        for index in range(3):
            calibrator.add_frame(REGION_IDS[0], index, [.10, .10])
        with self.assertRaises(ValueError):
            calibrator.freeze({REGION_IDS[1]: .11})
        self.assertFalse(calibrator.frozen)
        profile = calibrator.freeze({REGION_IDS[1]: .11, REGION_IDS[2]: .13})
        self.assertEqual(profile["widths_world"], dict(zip(REGION_IDS, [.10, .11, .13])))
        self.assertEqual(profile["records"][REGION_IDS[0]]["source"], "estimated")

    def test_invalid_settings_and_imports_are_rejected(self):
        for options in ({"match_id": ""}, {"coordinate_units": ""}, {"min_frames": 1},
                        {"min_frames": True}, {"width_bounds": (.18, .04)}, {"max_relative_mad": np.nan}):
            with self.assertRaises(ValueError):
                MatchWidthCalibrator(**options)
        base = MatchWidthCalibrator().freeze(.12)
        for key, value in (("frozen", False), ("widths_world", {}), ("records", {})):
            invalid = copy.deepcopy(base)
            invalid[key] = value
            with self.assertRaises(ValueError):
                MatchWidthCalibrator.from_profile(invalid)
        for fallback in (float("nan"), .2, {"unknown": .12}):
            with self.assertRaises(ValueError):
                MatchWidthCalibrator().freeze(fallback)


if __name__ == "__main__":
    unittest.main()
