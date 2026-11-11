"""Scoring cannot treat crop priors as paint truth or hide boundary failures."""
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.evaluation.evaluate_strict_band import (
    compose_result, geometric_support, projected_inputs, temporal_metrics, truth_metrics,
)
from white_line.observations import LineGeometry


class StrictBandMetricTests(unittest.TestCase):
    def test_nominal_support_excludes_expansion_and_finite_end_overrun(self):
        geometry=LineGeometry([5.,10.],[25.,10.],4.,8.)
        support=geometric_support((22,32),geometry)
        self.assertTrue(support[10,5])
        self.assertTrue(support[13,25])
        self.assertFalse(support[10,4])
        self.assertFalse(support[10,26])
        self.assertFalse(support[13,5])

    def test_crop_projected_inputs_are_copied_and_do_not_consume_truth(self):
        prior={"center_midline":{"endpoints":np.array([[5.,4.],[5.,20.]]),"widths":np.array([3.,3.])}}
        sample=SimpleNamespace(world_to_image=None,priors=prior,parent_priors=prior,
                               metadata={"truth":{"unusable_object":object()}})
        child,parent=projected_inputs(sample)
        child["center_midline"]["widths"][0]=8.
        self.assertEqual(prior["center_midline"]["widths"][0],3.)
        self.assertEqual(parent["center_midline"]["widths"][0],3.)

    def test_roi_support_violation_is_reported_without_relabelling_photo_truth(self):
        geometry=LineGeometry([5.,3.],[5.,17.],2.,2.)
        alpha=np.zeros((20,12),np.float32)
        alpha[4:17,4:7]=1.
        alpha[8,8]=.25
        region=SimpleNamespace(region_id="center_midline",status="protected",bbox=(0,0,12,20),
            protection_geometry=geometry,raw_protection_geometry=geometry,
            protection_alpha=alpha,diagnostics={})
        result=SimpleNamespace(regions=[region])
        priors={"center_midline":{"endpoints":[[5.,3.],[5.,17.]],"widths":[2.,2.]}}
        merged,records,metrics=compose_result(result,(20,12),priors,np.ones((20,12),np.float32))
        self.assertEqual(metrics["outside_own_geometry_mass"],.25)
        self.assertEqual(metrics["outside_own_geometry_pixels"],1)
        self.assertFalse(metrics["support_proxy_is_paint_accuracy"])
        self.assertEqual(records[0]["correction_endpoint_normal_offsets_px"],[0.,0.])
        self.assertIsNone(truth_metrics(SimpleNamespace(paint_gt=None),merged,merged,merged,merged))
        np.testing.assert_array_equal(merged,alpha)

    def test_motion_alignment_removes_translation_without_zeroing_missing_output(self):
        shape=(16,24)
        before=np.zeros(shape,np.float32);before[3:12,6:9]=1.
        after=np.zeros(shape,np.float32);after[3:12,8:11]=1.
        def packet(alpha):
            return dict(alpha=alpha,valid=np.ones(shape,np.float32),foreground=np.zeros(shape,np.float32),
                        ad_alpha=np.ones(shape,np.float32),original=np.zeros((*shape,3),np.uint8),
                        composite=np.zeros((*shape,3),np.uint8))
        motion=np.array([[1.,0.,2.],[0.,1.,0.],[0.,0.,1.]])
        score=temporal_metrics(packet(before),packet(after),motion)
        self.assertTrue(score["available"])
        self.assertEqual(score["alpha_l1_over_union_mass"],0.)
        missing=temporal_metrics(packet(before),packet(np.zeros_like(after)),motion)
        self.assertEqual(missing["alpha_l1_over_union_mass"],1.)
        self.assertTrue(missing["alpha_missing"])
        self.assertFalse(temporal_metrics(packet(before),packet(after),None)["available"])

    def test_synthetic_paint_intrusion_and_background_protection_are_separate(self):
        shape=(4,5)
        paint=np.zeros(shape,np.float32);paint[:,2]=1.
        sample=SimpleNamespace(paint_gt=paint,foreground_gt=np.zeros(shape,np.uint8),
            trench_gt=paint,missing_paint_gt=np.zeros(shape,np.uint8))
        alpha=paint.copy();alpha[:,0]=1.
        valid=ad=np.ones(shape,np.float32)
        score=truth_metrics(sample,alpha,1.-alpha,ad,valid)
        self.assertEqual(score["paint_intrusion_ratio"],0.)
        self.assertEqual(score["outside_true_footprint_protection_mass"],4.)
        score=truth_metrics(sample,np.zeros(shape,np.float32),ad,ad,valid)
        self.assertEqual(score["paint_intrusion_ratio"],1.)


if __name__=="__main__":
    unittest.main()
