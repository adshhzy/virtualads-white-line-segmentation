"""The release harness must keep all frozen methods and exact diff semantics."""
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.evaluation import run_visibility_stress
from scripts.evaluation import run_weak_holdout
from experiments.evaluation.evaluate_visibility import METHODS


class VisibilityHarnessTests(unittest.TestCase):
    def test_stress_keeps_six_methods_and_counts_missing_instead_of_zero_jitter(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            # Other test suites may deliberately patch sources; this test checks
            # replay/data contracts, source stability is tested separately.
            with patch.object(run_visibility_stress, '_visibility_source_hashes', return_value={'test': 'stable'}):
                run_visibility_stress.main(['--output', folder, '--frames', '8'])
            root = Path(folder)
            report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(tuple(report['methods']), METHODS)
            self.assertEqual(report['frozen_weak_v3_baseline']['source_git_tag'], 'weak-line-v3')
            with np.load(root / 'exact_masks.npz') as masks:
                self.assertEqual(set(masks.files), {'truth', *METHODS})
                for name in METHODS:
                    self.assertEqual(masks[name].shape, (8, 384, 512))
            for name in METHODS:
                rows = json.loads((root / (name + '.json')).read_text(encoding='utf-8'))
                self.assertEqual(len(rows), 8)
                for row in rows:
                    if row['aligned_pair_output_missing']:
                        self.assertIsNone(row['aligned_xor_over_union'])
            self.assertTrue((root / 'comparison.mp4').is_file())

    def test_holdout_uses_frozen_v3_and_separates_independent_frame_timing(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            with patch.object(run_weak_holdout, '_visibility_source_hashes', return_value={'test': 'stable'}):
                run_weak_holdout.main(['--output', folder])
            report = json.loads((Path(folder) / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(set(report['methods']), {'frozen_stage12', 'frozen_soft_v2', 'frozen_weak_v3', 'new_soft_spatial', 'new_robust_spatial'})
            self.assertEqual(report['trials'], 40)
            self.assertTrue(all(row['pixel_stage_ms'] >= 0 for row in report['rows']))
            self.assertTrue(all(row['occlusion_fp'] == 0 for row in report['rows']))
            frozen = [row for row in report['rows'] if row['method'] == 'frozen_weak_v3']
            default = [row for row in report['rows'] if row['method'] == 'new_soft_spatial']
            for old, new in zip(frozen, default):
                for field in ('tp', 'fp', 'fn', 'hole_fp', 'distractor_fp', 'occlusion_fp'):
                    self.assertEqual(old[field], new[field])

    @unittest.skipUnless(importlib.util.find_spec('PIL'), 'Pillow optional visual-report dependency')
    def test_review_diff_preserves_exact_added_removed_and_common_pixels(self):
        from scripts.visualization.render_visibility_focus import _difference, METHODS as review_methods
        previous = np.array([[0, 255], [255, 0]], np.uint8)
        current = np.array([[255, 0], [255, 0]], np.uint8)
        expected = np.array([[[40, 220, 40], [220, 40, 220]], [[180, 180, 180], [0, 0, 0]]], np.uint8)
        np.testing.assert_array_equal(_difference(previous, current), expected)
        np.testing.assert_array_equal(previous, [[0, 255], [255, 0]])
        np.testing.assert_array_equal(current, [[255, 0], [255, 0]])
        self.assertEqual(review_methods, METHODS)


if __name__ == '__main__':
    unittest.main()
