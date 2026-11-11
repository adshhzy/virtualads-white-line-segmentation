import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.audits.audit_width_warmup import audit_manifest, load_manifest
from white_line.block_lsd import BlockLineObservation
from white_line.projected_regions import REGION_IDS
from white_line.width_calibration import MatchWidthCalibrator, project_width_samples


def sample(width=4., quality=.9, position=(100., 60.), normal=(1., 0.)):
    return dict(width_px=width, quality=quality, position=list(position), normal=list(normal))


class WidthSampleGateTests(unittest.TestCase):
    def test_exclusive_rejections_preserve_sample_accounting(self):
        records = [sample(), sample(width=2., quality=.1), sample(quality=.2),
                   sample(width=np.nan), sample(normal=(2., 0.)), {'width_px': 4.}]
        values, weights, diagnostic = project_width_samples(records, np.diag([.02, .02, 1.]), [1., 0.])
        np.testing.assert_allclose(values, [.08])
        self.assertEqual(weights, [.9])
        self.assertEqual(diagnostic['reject_counts']['pixel_width_below_min'], 1)
        self.assertEqual(diagnostic['reject_counts']['quality_below_min'], 1)
        self.assertEqual(diagnostic['reject_counts']['invalid_normal'], 1)
        self.assertEqual(diagnostic['reject_counts']['nonfinite_sample'], 2)
        self.assertEqual(sum(diagnostic['reject_counts'].values()) + diagnostic['passed_count'], len(records))

    def test_actual_edge_normal_and_homography_scale_are_respected(self):
        record = sample(normal=(2 ** -.5, 2 ** -.5))
        matrix = np.diag([.02, .05, 1.])
        first, _, _ = project_width_samples([record], matrix, [1., 0.])
        second, _, _ = project_width_samples([record], -300. * matrix, [1., 0.])
        self.assertAlmostEqual(first[0], .08 / np.sqrt(2))
        np.testing.assert_allclose(first, second, atol=1e-12)

    def test_inverse_projection_crossing_horizon_is_rejected(self):
        matrix = np.array([[1., 0., 1.], [0., 1., 0.], [1., 0., 0.]])
        values, _, diagnostic = project_width_samples([sample(position=(0., 10.))], matrix, [1., 0.])
        self.assertEqual(values, [])
        self.assertEqual(diagnostic['reject_counts']['inverse_projection_horizon'], 1)

    def test_legacy_normal_fallback_does_not_override_explicit_invalid_normal(self):
        legacy = sample()
        del legacy['normal']
        values, _, diagnostic = project_width_samples([legacy, sample(normal=(0., 0.))],
            np.diag([.02, .02, 1.]), [1., 0.], fallback_normal=[1., 0.])
        self.assertEqual(len(values), 1)
        self.assertEqual(diagnostic['reject_counts']['invalid_normal'], 1)
        with self.assertRaises(ValueError):
            project_width_samples([], np.zeros((3, 3)), [1., 0.])

    def test_world_gates_count_distinct_failures_without_changing_acceptance(self):
        calibrator = MatchWidthCalibrator()
        result = calibrator.add_frame(REGION_IDS[0], 0, [np.nan, .02, .20, .12, .13], [1., 1., 1., 0., 1.])
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'], 'excessive_rejected_world_samples')
        counts = result['world_sample_counts']
        self.assertEqual(counts['reject_counts'], dict(nonfinite=1, below_bounds=1, above_bounds=1, nonpositive_weight=1))
        self.assertEqual(counts['passed_count'], 1)
        self.assertEqual(sum(counts['reject_counts'].values()) + counts['passed_count'], 5)
        self.assertEqual(counts['valid_sample_fraction'], .25)

    def test_censored_tail_cannot_create_a_false_stable_frozen_width(self):
        calibrator = MatchWidthCalibrator()
        for index in range(4):
            result = calibrator.add_frame(REGION_IDS[0], index, [.17, .17] + [.25] * 8)
            self.assertFalse(result['accepted'])
            self.assertEqual(result['frame_gate'], 'valid_sample_fraction_below_min')
            self.assertEqual(result['world_sample_counts']['pre_bounds_statistics']['median'], .25)
        with self.assertRaisesRegex(ValueError, 'explicit fallback'):
            calibrator.freeze({key: .12 for key in REGION_IDS[1:]})
        self.assertFalse(calibrator.frozen)

    def test_invalid_numbers_are_reported_separately_from_finite_sample_fraction(self):
        calibrator = MatchWidthCalibrator()
        result = calibrator.add_frame(REGION_IDS[0], 0, [.12, .12] + [np.nan] * 100)
        self.assertTrue(result['accepted'])
        counts = result['world_sample_counts']
        self.assertEqual(counts['finite_input_count'], 2)
        self.assertEqual(counts['valid_sample_fraction'], 1.)
        self.assertEqual(counts['reject_counts']['nonfinite'], 100)
        half = calibrator.add_frame(REGION_IDS[1], 0, [.12, .12, .3, .3])
        self.assertTrue(half['accepted'])
        self.assertEqual(half['valid_sample_fraction'], .5)

    def test_importing_an_old_frozen_profile_preserves_its_widths(self):
        old = MatchWidthCalibrator(min_valid_sample_fraction=0.)
        for key in REGION_IDS:
            for index in range(3):
                old.add_frame(key, index, [.17, .17] + [.25] * 8)
        profile = old.freeze()
        del profile['min_valid_sample_fraction']
        restored = MatchWidthCalibrator.from_profile(profile)
        self.assertEqual(restored.profile['widths_world'], profile['widths_world'])
        self.assertEqual(restored.profile, profile)
        with self.assertRaises(RuntimeError):
            restored.add_frame(REGION_IDS[0], 4, [.12, .12])

    def test_freeze_distinguishes_missing_insufficient_and_inconsistent_frames(self):
        calibrator = MatchWidthCalibrator()
        calibrator.add_frame(REGION_IDS[1], 0, [.12, .12])
        for index, width in enumerate((.05, .10, .18)):
            calibrator.add_frame(REGION_IDS[2], index, [width, width])
        records = calibrator.freeze(.12)['records']
        self.assertEqual(records[REGION_IDS[0]]['freeze_reason'], 'zero_valid_frames')
        self.assertEqual(records[REGION_IDS[1]]['freeze_reason'], 'insufficient_independent_frames')
        self.assertEqual(records[REGION_IDS[2]]['freeze_reason'], 'inconsistent_across_frames')
        self.assertTrue(all(row['source'] == 'explicit_fallback' for row in records.values()))


class WarmupAuditTests(unittest.TestCase):
    def _manifest(self, directory, warmup_count=3):
        path = Path(directory) / 'manifest.json'
        parents = [[[0., -2.], [0., 2.]], [[-1., -2.], [-1., 2.]], [[1., -2.], [1., 2.]]]
        data = dict(schema_version='width-warmup-audit-v1', dataset='unit-fixture',
            match_id='test', target_id=REGION_IDS[0], coordinate_units='normalized_pitch_chart',
            parent_segments_world=parents, surveyed_metric_calibration_available=False,
            independent_physical_width_gt_available=False, frames=[])
        for index in range(warmup_count + 1):
            image = np.zeros((120, 160, 3), np.uint8)
            image[0, 0] = index
            image_path = Path(directory) / f'{index}.png'
            cv2.imwrite(str(image_path), image)
            data['frames'].append(dict(image_path=image_path.name, image_size=[160, 120],
                image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                scene_id=f'static-{index}', frame_id=index, source_frame_id=str(index),
                split='warmup' if index < warmup_count else 'heldout',
                world_to_image=[[40., 0., 80.], [0., 20., 60.], [0., 0., 1.]]))
        path.write_text(json.dumps(data), encoding='utf-8')
        return path, data

    def test_heldout_observations_cannot_change_frozen_width_or_claim_physical_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = self._manifest(directory)
            def observer(image, prior):
                # Held-out view differs deliberately; it must not be pooled
                # into the three equal warmup measurements.
                width = 6.4 if image[0, 0, 0] == 3 else 4.8
                pairs = [sample(width=width, position=(80., y)) for y in (40., 60., 80.)]
                return BlockLineObservation(prior, .9, .9, .1, np.zeros((3, 2)), np.ones(3),
                                            pairs, {'reason': 'controlled_edges'})
            with patch('scripts.audits.audit_width_warmup.observe_full_line', side_effect=observer):
                result = audit_manifest(path)
        self.assertTrue(result['selected_target_estimated'])
        self.assertAlmostEqual(result['profile']['widths_world'][REGION_IDS[0]], .12)
        self.assertEqual(result['profile']['records'][REGION_IDS[0]]['accepted_frames'], 3)
        self.assertIsNone(result['profile']['widths_m'])
        self.assertFalse(result['physical_width_accuracy_verifiable'])
        comparison = result['frames'][-1]['optical_consistency']
        self.assertAlmostEqual(comparison['heldout_width_world'], .16)
        self.assertAlmostEqual(comparison['relative_disagreement'], 1 / 3)

    def test_insufficient_warmup_does_not_use_target_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = self._manifest(directory, warmup_count=2)
            def observer(image, prior):
                return BlockLineObservation(prior, .9, .9, .1, np.zeros((2, 2)), np.ones(2),
                    [sample(width=4.8), sample(width=4.8)], {'reason': 'controlled_edges'})
            with patch('scripts.audits.audit_width_warmup.observe_full_line', side_effect=observer):
                result = audit_manifest(path)
        self.assertFalse(result['selected_target_estimated'])
        self.assertIsNone(result['profile'])
        self.assertIsNotNone(result['freeze_error'])
        self.assertIsNone(result['frames'][-1]['optical_consistency'])

    def test_repeated_source_image_and_checksum_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, data = self._manifest(directory)
            broken = copy.deepcopy(data)
            broken['frames'][-1]['image_sha256'] = broken['frames'][0]['image_sha256']
            path.write_text(json.dumps(broken), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Repeated source'):
                load_manifest(path)
            data['frames'][0]['image_sha256'] = '0' * 64
            path.write_text(json.dumps(data), encoding='utf-8')
            with patch('scripts.audits.audit_width_warmup.observe_full_line') as observer:
                with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
                    audit_manifest(path)
                observer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
