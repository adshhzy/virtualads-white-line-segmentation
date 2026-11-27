from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import sys
import unittest

import numpy as np

from white_line.observation_preprocessing import prepare_local_observation_frame
from white_line.observations import LineGeometry
from white_line.parallel_line import observe_parallel_parents


class TorchParallelTests(unittest.TestCase):
    def test_paired_local_pixels_match_independent_reads_with_tapered_widths(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        from white_line._torch_parallel_profiles import _luma, sample_profiles
        frame = torch.tensor(np.random.default_rng(14).integers(0, 256, (83, 111, 3),
                             dtype=np.uint8), device='cuda').view(-1, 3)
        params = torch.tensor([
            [4, 20, .98, .2, 90, 1.5, 3, 16, .14, 6, 32, .15],
            [4, 20, .98, .2, 90, 5.5, 6, 16, .14, 6, 32, .15],
            [90, 1, -.5, .866, 96, 2, 8, 16, .14, 6, 32, .15],
            [90, 1, -.5, .866, 96, 5, 11.5, 16, .14, 6, 32, .15]], device='cuda')
        counts = torch.tensor([41, 41, 17, 17], device='cuda')
        size = torch.tensor([[83, 111, 0, 0, 0]] * 4, device='cuda')
        reference = sample_profiles(frame, None, params, counts, 48, size, unit_stride=True)
        actual = sample_profiles(frame, None, params, counts, 48, size, unit_stride=True, paired_pixels=True)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        packed = sample_profiles(_luma(frame), None, params, counts, 48, size, unit_stride=True,
                                 paired_pixels=True)
        torch.testing.assert_close(packed, reference, atol=2e-6, rtol=1e-5)

    def test_captured_roi_upload_reads_current_frame_and_projection(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        from white_line._torch_parallel import get_detector
        from white_line.parallel_line import PLAN_DTYPE

        detector = get_detector()
        plans = np.empty(6, dtype=PLAN_DTYPE)
        plans['profiles'] = (112, 112, 27, 27, 27, 27)
        with patch.object(detector, '_upload', wraps=detector._upload) as dynamic_upload:
            for paint_shift, prior_shift in ((3, 0), (-2, 1), (4, 2)):
                image = np.full((170, 880, 3), 57, np.uint8)
                for y in (40, 120):
                    image[y + paint_shift - 2:y + paint_shift + 3] = 225
                for i, y in enumerate((40, 120, 40, 40, 120, 120)):
                    x, length = (10, 820) if i < 2 else (240, 156)
                    width = 7. if i in (3, 5) else 5.
                    plans['parameters'][i] = (x, y+prior_shift, 1, 0, length, width,
                                               width, 16, .14, 6, 32, .15)
                result = detector.detect(image, None, plans, merge_reviews=True)
                np.testing.assert_array_equal(result[:2, 7], [0., 0.])
                np.testing.assert_allclose(result[:2, :2], paint_shift-prior_shift, atol=.4)
            dynamic_upload.assert_not_called()

    def test_clipped_sampling_plan_preserves_taper_and_custom_widths(self):
        from white_line.parallel_line import _parameters
        from white_line.projected_regions import _clip_segment

        class CustomWidth(LineGeometry):
            def widths_at(self, points):
                return np.array([2., 7.])

        for cls in (LineGeometry, CustomWidth):
            for p0, p1 in (([1600., 230.], [-1400., 40.]), ([-1400., 40.], [1600., 230.]),
                           ([25., 80.], [25., 230.]), ([5., -5000.], [5., 60000.]),
                           ([390., 20.], [390., 400.])):
                prior = cls(p0, p1, .25, 18.)
                reference = _clip_segment(np.array([p0, p1]), -16, -16, 335, 255)
                for blur in (0., 5.):
                    plan, reason = _parameters(prior, (240, 320), 16, 6, 32, 10., blur)
                    if reference is None:
                        self.assertEqual(reason, 'parent_out_of_frame')
                        continue
                    self.assertIsNone(reason)
                    np.testing.assert_array_equal(plan[0], reference)
                    widths = np.minimum(np.hypot(prior.widths_at(reference), blur), 10.)
                    np.testing.assert_array_equal(np.asarray(plan[3], np.float32), widths.astype(np.float32))

    def test_short_review_graph_matches_dense_fit_and_handles_longer_reviews(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        from white_line._torch_parallel_profiles import sample_profiles
        from white_line._torch_parallel_fit import fit_profiles
        from white_line._torch_parallel import get_detector
        from white_line.parallel_line import PLAN_DTYPE

        height, width = 280, 1000
        image = np.full((height, width, 3), (40, 93, 40), np.uint8)
        mask = np.zeros((height, width), np.uint8)
        for i in range(6):
            y = 26 + 44*i
            image[y-2:y+3] = 220
            mask[y-6:y+7, 95:160] = 255
        size = torch.tensor([[height, width, 0, 0, 0]]*6, device='cuda')
        frame = torch.from_numpy(image).cuda().view(-1, 3)
        for n_parent, n_local, blocked in ((112,48,False), (128,48,True), (151,31,False), (151,49,False)):
            batch = np.empty(6, dtype=PLAN_DTYPE)
            batch['profiles'] = (n_parent, 87, n_local, 31, 32, 17)
            for i,n in enumerate(batch['profiles']):
                batch['parameters'][i] = (10,26+44*i-(i%4),1,0,6*(n-1),5,5,16,.14,6,32,.15)
            counts = torch.tensor(batch['profiles'].copy(),device='cuda').long()
            plans = torch.tensor(batch['parameters'].copy(),device='cuda')
            occlusion = torch.from_numpy(mask).cuda().flatten() if blocked else None
            scores = sample_profiles(frame,occlusion,plans,counts,160,image_size=size)
            gold = fit_profiles(scores, plans, counts, bounded_response=True, include_middle_support=True,
                include_profile_support=True, fixed_rows=160, envelope=True).cpu().numpy()
            actual = get_detector().detect(image,mask if blocked else None,batch,merge_reviews=True,
                                           include_profile_support=True)
            self.assertTrue(np.all(gold[:,7]==0))
            np.testing.assert_array_equal(actual[:,12:],gold[:,12:])
            np.testing.assert_allclose(actual[:,:12],gold[:,:12],rtol=1e-4,atol=1e-4)

    def test_merged_reviews_share_one_wait_and_isolate_concurrent_masks(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        from white_line import FullLineSegmenter
        from white_line._torch_parallel import get_detector

        image = np.full((260, 1280, 3), (27, 88, 32), np.uint8)
        targets, parents = {}, {}
        for i, key in enumerate(('center_midline', 'left_penalty_front', 'right_penalty_front')):
            y = 55 + i*75
            image[y+2:y+7, 543:668] = 225
            targets[key] = dict(endpoints=[[540, y], [670, y]], widths=[5, 5])
            parents[key] = dict(endpoints=[[10, y], [1260, y]], widths=[5, 5])
        mask = np.ones(image.shape[:2], np.uint8)
        options = dict(processing_mode='independent', independent_correction_mode='evidence',
                       retry_rejected_targets=True, retry_blurred_targets=True)

        def run(core, ids, blocked):
            result = core.process_projected(image, 2, 0., priors={k: targets[k] for k in ids},
                parent_priors={k: parents[k] for k in ids}, occlusion_mask=mask if blocked else None)
            return [(r.region_id, result.diagnostics['parents'][r.region_id]['observation_used'],
                     r.protection_geometry.p0.copy()) for r in result.regions if r.region_id in ids]

        cases = [(list(targets)[:n], blocked) for n in (1, 2, 3) for blocked in (False, True)]
        with FullLineSegmenter(**options, observer_options={'lsd_backend':'torch_parallel'}) as serial, \
            FullLineSegmenter(**options, observer_options={'lsd_backend':'torch_parallel',
                                                         'merge_target_reviews':True}) as merged:
            expected = [run(serial, *case) for case in cases]
            with patch.object(get_detector(), '_done', wraps=get_detector()._done) as fence:
                with ThreadPoolExecutor(3) as pool:
                    actual = list(pool.map(lambda case: run(merged, *case), cases))
                self.assertEqual(fence.synchronize.call_count, len(cases))
            for (_, blocked), old, new in zip(cases, expected, actual):
                for (rid, used, point), (rid2, used2, point2) in zip(old, new, strict=True):
                    self.assertEqual((rid, used), (rid2, used2))
                    self.assertEqual(used, not blocked)
                    np.testing.assert_allclose(point, point2, rtol=0, atol=.01)

    def test_end_support_uses_only_visible_thirds_in_target_order(self):
        from white_line.parallel_line import _end_support
        anchors = np.array([[5., 9.], [95., 9.]])
        flags = np.zeros(16, dtype=bool)
        flags[[0, 8, 9, 10, 11, 12, 15]] = True
        target = np.array([[23., 9.], [77., 9.]])
        self.assertEqual(_end_support(anchors, flags, target), ([0, 4], [False, False]))
        flags[0] = False
        self.assertEqual(_end_support(anchors, flags, target), ([0, 4], [True, False]))
        self.assertEqual(_end_support(anchors, flags, target[::-1]), ([4, 0], [False, True]))

    def test_edge_translation_requires_agreement_at_both_visible_ends(self):
        from white_line.parallel_line import _edge_translation
        from white_line.block_lsd import BlockLineObservation
        target = LineGeometry([180, 40], [1_200, 40], 2.4, 2.4)
        visible = np.array([[180., 40.], [260., 40.]])
        def measure(y0, y1, counts=(5, 4), span=76):
            line = LineGeometry([180, y0], [260, y1], 2.4, 2.4)
            local = BlockLineObservation(line, .3, .8, .7, np.empty((0, 2)), np.empty(0),
                    diagnostics=dict(target_end_inliers=counts, support_span_px=span))
            return _edge_translation(local, target, visible)
        self.assertAlmostEqual(measure(42.3, 41.8), 1.2)
        self.assertAlmostEqual(measure(37.7, 38.2), -1.2)
        self.assertIsNone(measure(40.4, 41.9))
        self.assertIsNone(measure(38., 42.))
        self.assertIsNone(measure(42., 42., counts=(6, 1)))
        self.assertIsNone(measure(42., 42., span=60))

    def test_local_verification_can_replace_or_retain_a_valid_parent(self):
        from types import SimpleNamespace
        from white_line.block_lsd import BlockLineObservation
        from white_line.parallel_line import retry_rejected_segments

        image = np.zeros((100, 400, 3), np.uint8)
        parent = LineGeometry([380, 40], [10, 40], 4., 4.)
        target = LineGeometry([80, 40], [220, 40], 4., 4.)
        child = SimpleNamespace(endpoints=np.array([target.p0, target.p1]), widths=[4., 4.],
                                bbox=(0, 0, 400, 100))
        def observation(line, ends):
            return BlockLineObservation(line, .5, .7, .6, np.empty((0, 2)), np.empty(0),
                diagnostics=dict(reason='parallel_profile_consensus', target_end_inliers=ends,
                    support_span_px=124., middle_inliers=5))
        for shift, far_shift, ends, replace in ((-2., 3., [8, 7], True), (2.5, 3., [8, 7], False),
                (-2., -2., [8, 7], False), (-2., 3., [0, 7], False)):
            primary = observation(parent.translated(0., 3.), [0, 8])
            primary.diagnostics['target_end_extrapolated'] = [True, False]
            local = observation(LineGeometry(target.p0+[0,shift], target.p1+[0,far_shift], 4., 4.), ends)
            output = [primary]
            with self.subTest(shift=shift, ends=ends), patch('white_line.parallel_line.observe_parallel_parents',
                    return_value=[local]) as observer:
                retry_rejected_segments(image, [parent], output, [child], prepared=None, options={})
                observer.assert_called_once()
                self.assertIs(output[0], local if replace else primary)
                if replace:
                    self.assertEqual(local.diagnostics['parent_rejection_reason'], 'unsupported_target_end')
        primary.diagnostics['target_end_extrapolated'] = [False, False]
        with patch('white_line.parallel_line.observe_parallel_parents') as observer:
            retry_rejected_segments(image, [parent], [primary], [child], prepared=None, options={})
            observer.assert_not_called()

    def test_blurred_target_retry_preserves_width_and_requires_distributed_paint(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        from white_line import FullLineSegmenter

        def projected(left, right):
            return {'center_midline': {'endpoints': [[left, 500], [right, 500]], 'widths': [2.2, 2.8]}}

        # A low-contrast thin stripe after optical blur. Its centre has a known
        # slope of 0.01 and is four pixels below the prior at the target midpoint.
        y, x = np.ogrid[:1080, :640]
        center = 504. + .01 * (x - 320.)
        response = np.rint(22. * np.exp(-.5 * ((y - center) / 3.)**2)).astype(np.uint8)
        options = dict(processing_mode='independent', independent_correction_mode='evidence',
                       observer_options={'lsd_backend': 'torch_parallel'}, retry_rejected_targets=True)
        args = dict(priors=projected(145, 495), parent_priors=projected(50, 590))
        cases = [
            ('intact', [(75, 560)]), ('occluded', [(75, 560)]), ('grass', []),
            ('short', [(300, 340)]), ('two patches', [(208, 226), (412, 430)]),
            ('sparse across target', [(155, 185), (250, 280), (335, 365), (440, 470)]),
            ('mostly offscreen', [(75, 640)]),
        ]
        with FullLineSegmenter(**options) as baseline, FullLineSegmenter(**options, retry_blurred_targets=True) as core:
            for name, intervals in cases:
                with self.subTest(case=name):
                    frame = np.full((1080, 640, 3), (27, 88, 32), np.uint8)
                    for left, right in intervals:
                        frame[:, left:right] += response[:, left:right, None]
                    mask = np.ones(frame.shape[:2], np.uint8) if name == 'occluded' else None
                    geometry = args
                    if name == 'mostly offscreen':
                        geometry = dict(priors=projected(145, 1350), parent_priors=projected(50, 1570))
                    old = baseline.process_projected(frame, 0, 0., occlusion_mask=mask, **geometry)
                    new = core.process_projected(frame, 0, 0., occlusion_mask=mask, **geometry)
                    self.assertFalse(old.diagnostics['parents']['center_midline']['observation_used'])
                    detail = new.diagnostics['parents']['center_midline']
                    self.assertEqual(detail['observation_used'], name == 'intact')
                    if name == 'intact':
                        self.assertEqual(detail['observation_scope'], 'target_retry')
                        self.assertEqual(detail['observation']['optical_blur_px'], 5.)
                        line = new.regions[0].protection_geometry
                        np.testing.assert_allclose([line.p0[1], line.p1[1]], [502.25, 505.75], atol=.4)
                        np.testing.assert_allclose([line.width0, line.width1], [2.2, 2.8])
                        self.assertAlmostEqual(line.length, 350.)
                    else:
                        np.testing.assert_array_equal(new.regions[0].protection_alpha, old.regions[0].protection_alpha)
                        if name == 'sparse across target':
                            self.assertEqual(detail['observation']['blur_retry_reason'], 'insufficient_blurred_target_support')
                        if name == 'mostly offscreen':
                            self.assertEqual(detail['observation']['blur_retry_reason'], 'insufficient_blurred_target_extent')

    def test_target_retry_needs_evidence_beyond_a_short_mark_and_respects_occlusion(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')
        from white_line import FullLineSegmenter

        def projected(left, right):
            return {'center_midline': {'endpoints': [[left, 70], [right, 70]], 'widths': [5, 5]}}

        options = dict(processing_mode='independent', independent_correction_mode='evidence',
                       observer_options={'lsd_backend': 'torch_parallel'})
        target = projected(540, 670)
        with FullLineSegmenter(**options) as baseline, FullLineSegmenter(**options, retry_rejected_targets=True) as core:
            cases = [([(543, 667)], False, True), ([(584, 624)], False, False),
                     ([(554, 574), (636, 656)], False, False), ([(543, 667)], True, False)]
            for intervals, blocked, expected in cases:
                with self.subTest(painted=intervals, blocked=blocked):
                    image = np.full((140, 1280, 3), (27, 88, 32), np.uint8)
                    for a, b in intervals:
                        image[72:77, a:b] = 225
                    mask = np.full(image.shape[:2], 255, np.uint8) if blocked else None
                    args = dict(priors=target, parent_priors=projected(10, 1260), occlusion_mask=mask)
                    old = baseline.process_projected(image, 0, 0., **args)
                    new = core.process_projected(image, 0, 0., **args)
                    self.assertFalse(old.diagnostics['parents']['center_midline']['observation_used'])
                    detail = new.diagnostics['parents']['center_midline']
                    self.assertEqual(detail['observation_used'], expected)
                    result = new.regions[0]
                    if expected:
                        self.assertEqual(detail['observation_scope'], 'target_retry')
                        self.assertIn('parent_rejection_reason', detail['observation'])
                        self.assertAlmostEqual(result.protection_geometry.midpoint[1], 74., delta=.5)
                        self.assertEqual(result.protection_geometry.width0, 5.)
                        self.assertAlmostEqual(result.protection_geometry.length, 130.)
                    else:
                        np.testing.assert_array_equal(result.protection_alpha, old.regions[0].protection_alpha)

    def test_each_chunk_returns_its_own_lines_after_graph_readback(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')

        frame = np.full((224, 330, 3), 50, np.uint8)
        priors = []
        centers = [23, 66, 102, 148, 185]
        for index, y in enumerate(centers):
            frame[y-2:y+3] = 225
            predicted_y = y + index - 2
            priors.append(LineGeometry([12, predicted_y], [315, predicted_y], 5, 5))
        # Five active priors share the pinned result buffer across 3- and 2-line graphs.
        observed = observe_parallel_parents(frame, priors, lsd_backend='torch_parallel')
        np.testing.assert_allclose([o.geometry.midpoint[1] for o in observed], centers, atol=.4)

    def test_math_keeps_fp32_with_a_different_host_default(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('PyTorch unavailable')
        from white_line._torch_parallel_fit import fit_profiles
        from white_line._torch_parallel_profiles import sample_profiles

        image = torch.full((80, 160, 3), 58, dtype=torch.uint8)
        image[37:42] = 224
        plans = torch.tensor([[8, 35, 1, 0, 135, 5, 5, 16, .14, 6, 32, .15]], dtype=torch.float32)
        counts = torch.tensor([24], dtype=torch.int64)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            scores = sample_profiles(image, None, plans, counts, 24)
            values = fit_profiles(scores, plans, counts)
        finally:
            torch.set_default_dtype(previous)
        self.assertEqual(scores.dtype, torch.float32)
        self.assertEqual(values.dtype, torch.float32)
        self.assertEqual(values[0, 7].item(), 0.)
        np.testing.assert_allclose(values[0, :2].numpy(), [4, 4], atol=.4)

    def test_replayed_graph_uses_current_roi_and_mask_for_each_caller(self):
        try:
            import torch
        except (ImportError, OSError):
            self.skipTest('CUDA PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA device unavailable')

        def observe(args):
            width, offset, mask_mode, mask_value = args
            frame = np.full((96, width, 3), (46, 91, 51), dtype=np.uint8)
            frame[46+offset:51+offset] = 224
            mask = None
            if mask_mode:
                mask = np.full(frame.shape[:2], mask_value, dtype=type(mask_value))
                if mask_mode == 'partial':
                    mask[:, :width//3] = mask[:, 2*width//3:] = 0
            prior = LineGeometry([8, 48], [width-9, 48], 5, 5)
            ctx = prepare_local_observation_frame(frame, occlusion_mask=mask)
            observed, empty = observe_parallel_parents(frame, [prior, None], prepared=ctx, lsd_backend='torch_parallel')
            self.assertIsNone(empty)
            self.assertEqual(observed.diagnostics['lsd_backend'], 'torch_parallel')
            if mask_mode == 'blocked':
                self.assertIsNone(observed.geometry)
            else:
                self.assertIsNotNone(observed.geometry)
                self.assertLess(abs(observed.geometry.midpoint[1]-48-offset), .45)
                np.testing.assert_allclose(observed.geometry.direction, [1, 0], atol=.004)
                self.assertEqual(observed.geometry.width0, 5)

        # Exercise all single-line row buckets and mask-to-unmasked transitions.
        # Small fractions and wide integers must survive staging as nonzero.
        tasks = [(240, 3, 'partial', np.uint8(255)), (450, -2, 'partial', True),
                 (590, 2, 'blocked', np.int16(-256)), (590, 2, None, None),
                 (732, -4, 'blocked', np.float32(.25)), (732, -4, None, None)]
        with patch.dict(sys.modules, {'white_line._cuda_parallel': None, 'white_line._cuda_lsd': None}):
            for task in tasks:
                observe(task)
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(observe, tasks))
