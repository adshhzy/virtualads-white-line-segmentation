import copy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from white_line.block_lsd import BlockLineObservation
from white_line.full_line import FullLineSegmenter
from white_line.observations import LineGeometry
from white_line.projected_regions import REGION_IDS, project_regions
from white_line.protection import ProtectedWhiteLineSegmenter, protection_alpha
from white_line.width_calibration import MatchWidthCalibrator


SHAPE = (240, 320, 3)
H = np.array([[30., 0., 160.], [0., 20., 120.], [0., 0., 1.]])
PARENTS = np.array([[[0., -4.], [0., 4.]], [[-3., -4.], [-3., 4.]], [[3., -4.], [3., 4.]]])
CHILDREN = PARENTS.copy()
CHILDREN[:, :, 1] = [-1.5, 1.5]


def frame():
    image = np.full(SHAPE, (27, 88, 31), np.uint8)
    for x in (70, 160, 250):
        cv2.line(image, (x, 40), (x, 200), (230, 236, 230), 4)
    return image


def world_arguments(matrix=None):
    return dict(world_to_image=H if matrix is None else matrix,
                parent_segments_world=PARENTS, segments_world=CHILDREN)


def priors(x=160., y0=90., y1=150., width=4.):
    return {"center_midline": {"endpoints": [[x, y0], [x, y1]], "widths": [width, width]}}


def observation(prior, *, dx=0., width=None, confidence=.95, no_geometry=False):
    positions = prior.p0 + np.array([.2, .5, .8])[:, None] * (prior.p1 - prior.p0)
    geometry = None if no_geometry else LineGeometry(prior.p0 + [dx, 0.], prior.p1 + [dx, 0.],
                                                    prior.width0 if width is None else width,
                                                    prior.width1 if width is None else width)
    widths = prior.widths_at(positions) if width is None else np.full(3, width)
    samples = [dict(position=p.tolist(), width_px=float(w), quality=.9) for p, w in zip(positions, widths)]
    return BlockLineObservation(geometry, confidence, .9, .1, positions, np.ones(3),
                                samples, {"reason": "controlled_test_observation"})


def exact_observer(image, prior, **kwargs):
    return observation(prior)


def empty_observer(image, prior, **kwargs):
    return observation(prior, no_geometry=True, confidence=0.)


def frozen_segmenter(**kwargs):
    result = FullLineSegmenter(estimate_motion=False, **kwargs)
    result.freeze_widths(.12)
    return result


class FullLineMatchConfigurationTests(unittest.TestCase):
    def test_owned_match_templates_cover_warmup_live_and_temporary_overrides(self):
        from scripts.benchmarks.benchmark_realtime import compare_results
        parents, children = PARENTS.copy(), CHILDREN.copy()
        options = dict(estimate_motion=False, processing_mode='independent',
            min_warmup_frames=2, observer_options={'backend': 'python', 'compute_uncertainty': False})
        with FullLineSegmenter(parent_segments_world=parents, segments_world=children,
                **options) as configured, FullLineSegmenter(**options) as explicit:
            self.assertTrue(parents.flags.writeable and children.flags.writeable)
            parents[:] += 100.
            children[:] -= 100.
            with patch('white_line.full_line.observe_full_line', side_effect=exact_observer):
                for index in range(2):
                    configured.observe_warmup(frame(), index, index * 33., world_to_image=H)
                    explicit.observe_warmup(frame(), index, index * 33., **world_arguments())
            self.assertEqual(configured.freeze_widths(), explicit.freeze_widths())
            narrow = CHILDREN.copy()
            narrow[:, :, 1] = [-.75, .75]
            longer = PARENTS.copy()
            longer[:, :, 1] = [-5., 5.]
            cases = (({}, PARENTS, CHILDREN), ({'segments_world': narrow}, PARENTS, narrow),
                     ({'parent_segments_world': longer}, longer, CHILDREN), ({}, PARENTS, CHILDREN))
            for index, (override, parent, child) in enumerate(cases):
                with self.subTest(override=list(override)):
                    expected = explicit.process(frame(), index + 2, (index + 2) * 33.,
                        world_to_image=H, parent_segments_world=parent, segments_world=child)
                    actual = configured.process(frame(), index + 2, (index + 2) * 33.,
                        world_to_image=H, **override)
                    self.assertTrue(compare_results(expected, actual)['bitwise_exact'])
                    self.assertEqual(sum(r.protection_alpha is not None for r in actual.regions), 3)

    def test_constructor_rejects_incompatible_omitted_side_and_nonfinite_planar_z(self):
        bad_z = np.dstack((CHILDREN, np.zeros((3, 2))))
        bad_z[0, 0, 2] = np.nan
        invalid = ({'parent_segments_world': PARENTS}, {'segments_world': CHILDREN},
            {'parent_segments_world': PARENTS, 'segments_world': bad_z},
            {'parent_segments_world': PARENTS, 'segments_world': CHILDREN[:2]},
            {'parent_segments_world': PARENTS, 'segments_world': CHILDREN + [1., 0.]})
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                FullLineSegmenter(**options)



class FullLineTests(unittest.TestCase):
    def test_three_live_modes_keep_legal_options_out_of_fixed_lsd_warmup(self):
        from white_line.block_lsd import observe_full_line as actual_lsd
        options = {
            'lsd': {'tile_length_px': 80, 'search_radius_px': 12.},
            'profile': {'max_profiles': 12, 'normal_step_px': 1., 'search_radius_px': 9.},
            'hybrid': {'max_profiles': 12, 'refine_radius_px': 2., 'search_radius_px': 9.},
        }
        for mode, live_options in options.items():
            with self.subTest(mode=mode):
                segmenter = FullLineSegmenter(observer_mode=mode, observer_options=live_options,
                                              estimate_motion=False)
                with patch('white_line.full_line.observe_full_line', wraps=actual_lsd) as observer:
                    report = segmenter.observe_warmup(frame(), 0, 0., **world_arguments())
                self.assertEqual(observer.call_count, 3)
                self.assertEqual(report['phase'], 'warmup')
                expected = live_options if mode == 'lsd' else {'search_radius_px': 16.}
                for call in observer.call_args_list:
                    self.assertEqual({key: value for key, value in call.kwargs.items() if key != 'prepared'}, expected)
                self.assertEqual(segmenter.observer_options, live_options)
                segmenter.freeze_widths(.12)
                result = segmenter.process(frame(), 1, 33., **world_arguments())
                self.assertEqual(result.diagnostics['observer_mode'], mode)

    def test_explicit_warmup_lsd_options_are_independent_and_owned(self):
        from white_line.block_lsd import observe_full_line as actual_lsd
        for mode in ('lsd', 'profile', 'hybrid'):
            warmup = {'tile_length_px': 96, 'search_radius_px': 10.}
            live = {'sample_spacing_px': 12., 'search_radius_px': 8.}
            segmenter = FullLineSegmenter(observer_mode=mode, observer_options=live,
                warmup_lsd_options=warmup, estimate_motion=False)
            warmup['tile_length_px'] = 1
            live['sample_spacing_px'] = 1.
            with patch('white_line.full_line.observe_full_line', wraps=actual_lsd) as observer:
                segmenter.observe_warmup(frame(), 0, 0., **world_arguments())
            for call in observer.call_args_list:
                self.assertEqual(call.kwargs['tile_length_px'], 96)
                self.assertEqual(call.kwargs['search_radius_px'], 10.)
                self.assertNotIn('sample_spacing_px', call.kwargs)
            self.assertEqual(segmenter.observer_options['sample_spacing_px'], 12.)
        empty = FullLineSegmenter(observer_options={'tile_length_px': 80}, warmup_lsd_options={})
        self.assertEqual(empty.warmup_lsd_options, {'search_radius_px': 16.})

    def test_unknown_warmup_options_are_not_silently_ignored(self):
        segmenter = FullLineSegmenter(observer_mode='profile', observer_options={'max_profiles': 12},
            warmup_lsd_options={'not_an_lsd_argument': True}, estimate_motion=False)
        with self.assertRaises(TypeError):
            segmenter.observe_warmup(frame(), 0, 0., **world_arguments())
        self.assertFalse(segmenter._warmup_seen)
        self.assertTrue(all(not records for records in segmenter.width_calibrator._frames.values()))

    def test_explicit_warmup_freeze_live_lifecycle(self):
        segmenter = FullLineSegmenter(match_id="match-a", estimate_motion=False)
        with self.assertRaises(RuntimeError):
            segmenter.process(frame(), 0, 0., **world_arguments())
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            for index in range(3):
                report = segmenter.observe_warmup(frame(), index, index * 33., **world_arguments())
                self.assertTrue(all(row["accepted"] for row in report["lines"].values()))
        profile = segmenter.freeze_widths()
        for key in REGION_IDS:
            self.assertAlmostEqual(profile["widths_world"][key], .12)
            self.assertEqual(profile["records"][key]["accepted_frames"], 3)
            self.assertEqual(profile["records"][key]["source"], "estimated")
        with self.assertRaises(RuntimeError):
            segmenter.observe_warmup(frame(), 3, 99., **world_arguments())
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            result = segmenter.process(frame(), 3, 99., **world_arguments())
        self.assertFalse(result.diagnostics["width_feedback_from_live_pixels"])
        self.assertEqual(segmenter.width_profile, profile)

    def test_warmup_duplicate_is_rejected_before_any_line_is_added(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            segmenter.observe_warmup(frame(), 1, 33., **world_arguments())
            before = copy.deepcopy(segmenter.width_calibrator._frames)
            with self.assertRaises(ValueError):
                segmenter.observe_warmup(frame(), 1, 34., **world_arguments())
        self.assertEqual(segmenter.width_calibrator._frames, before)

    def test_no_edge_evidence_requires_explicit_fallback_with_provenance(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        def absent(image, prior, **kwargs):
            result = empty_observer(image, prior)
            result.width_samples = []
            return result
        with patch("white_line.full_line.observe_full_line", side_effect=absent):
            for index in range(3):
                segmenter.observe_warmup(frame(), index, index * 33., **world_arguments())
        with self.assertRaises(ValueError):
            segmenter.freeze_widths()
        profile = segmenter.freeze_widths(.11)
        self.assertTrue(all(row["source"] == "explicit_fallback" for row in profile["records"].values()))
        self.assertTrue(all(row["accepted_frames"] == 0 for row in profile["records"].values()))

    def test_warmup_ids_and_times_are_independently_increasing_within_each_scene(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            segmenter.observe_warmup(frame(), 5, 100., scene_id="shot-a", **world_arguments())
            before = copy.deepcopy(segmenter.width_calibrator._frames)
            for frame_id, timestamp in ((4, 133.), (6, 100.), (6, 90.)):
                with self.assertRaises(ValueError):
                    segmenter.observe_warmup(frame(), frame_id, timestamp, scene_id="shot-a", **world_arguments())
                self.assertEqual(segmenter.width_calibrator._frames, before)
            segmenter.observe_warmup(frame(), 6, 133., scene_id="shot-a", **world_arguments())

    def test_warmup_rejects_repeat_even_when_first_frame_had_no_width_evidence(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        def no_widths(image, prior, **kwargs):
            result = empty_observer(image, prior)
            result.width_samples = []
            return result
        with patch("white_line.full_line.observe_full_line", side_effect=no_widths):
            result = segmenter.observe_warmup(frame(), 0, 0., scene_id="shot-a", **world_arguments())
        self.assertTrue(all(not row["accepted"] for row in result["lines"].values()))
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            with self.assertRaises(ValueError):
                segmenter.observe_warmup(frame(), 0, 33., scene_id="shot-a", **world_arguments())
        self.assertTrue(all(not values for values in segmenter.width_calibrator._frames.values()))

    def test_warmup_new_shot_can_reset_clock_but_previously_seen_keys_stay_rejected(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            segmenter.observe_warmup(frame(), 5, 100., scene_id="shot-a", **world_arguments())
            segmenter.observe_warmup(frame(), 0, 0., scene_id="shot-b", **world_arguments())
            segmenter.observe_warmup(frame(), 6, 133., scene_id="shot-a", **world_arguments())
            with self.assertRaises(ValueError):
                segmenter.observe_warmup(frame(), 5, 166., scene_id="shot-a", **world_arguments())
        self.assertTrue(all(len(values) == 3 for values in segmenter.width_calibrator._frames.values()))

    def test_tracking_reset_does_not_forget_warmup_seen_frames(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        def no_widths(image, prior, **kwargs):
            result = empty_observer(image, prior)
            result.width_samples = []
            return result
        with patch("white_line.full_line.observe_full_line", side_effect=no_widths):
            segmenter.observe_warmup(frame(), 0, 0., **world_arguments())
        segmenter.reset_tracking()
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            with self.assertRaises(ValueError):
                segmenter.observe_warmup(frame(), 0, 33., **world_arguments())

    def test_rejected_warmup_input_and_observer_failure_do_not_consume_frame(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        with self.assertRaises(ValueError):
            segmenter.observe_warmup(frame(), 0, 0., world_to_image=np.zeros((3, 3)))
        calls = []
        def fail_second(image, prior, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("warmup observer failure")
            return observation(prior)
        with patch("white_line.full_line.observe_full_line", side_effect=fail_second):
            with self.assertRaises(RuntimeError):
                segmenter.observe_warmup(frame(), 0, 0., **world_arguments())
        self.assertTrue(all(not values for values in segmenter.width_calibrator._frames.values()))
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            segmenter.observe_warmup(frame(), 0, 0., **world_arguments())
        self.assertTrue(all(len(values) == 1 for values in segmenter.width_calibrator._frames.values()))

    def test_live_measured_widths_cannot_change_frozen_projection_even_under_zoom(self):
        segmenter = frozen_segmenter()
        profile = segmenter.width_profile
        for index, zoom in enumerate((1., 1.2, .9)):
            pixel_change = np.array([[zoom, 0., 160 * (1 - zoom)], [0., zoom, 120 * (1 - zoom)], [0., 0., 1.]])
            matrix = pixel_change @ H
            def wildly_wide(image, prior, **kwargs):
                return observation(prior, dx=2., width=35.)
            with patch("white_line.full_line.observe_full_line", side_effect=wildly_wide):
                result = segmenter.process(frame(), index, index * 33., **world_arguments(matrix), motion_h=np.eye(3))
            expected = project_regions(SHAPE, matrix, segments=CHILDREN, physical_line_width=.12)
            for region, projected in zip(result.regions, expected):
                np.testing.assert_allclose([region.protection_geometry.width0, region.protection_geometry.width1], projected.widths, rtol=0, atol=1e-12)
                self.assertEqual(region.diagnostics["protection"]["width_source"], "frozen_world_width_projection")
            self.assertEqual(segmenter.width_profile, profile)

    def test_all_three_inputs_are_culled_each_frame_in_world_and_pixel_modes(self):
        # All three targets cross both the top and bottom edges. Panning moves
        # successively more of them beyond the right edge of the image.
        expected = (REGION_IDS, REGION_IDS[:2], REGION_IDS[1:2], ())
        for entry in ('world', 'projected'):
            with self.subTest(entry=entry), frozen_segmenter(processing_mode='independent') as core:
                for index, (pan, visible_ids) in enumerate(zip((0., 100., 210., 600.), expected)):
                    matrix = H.copy()
                    matrix[0, 2] += pan
                    matrix[1, 1] = 100.
                    with patch('white_line.full_line.observe_full_line', side_effect=exact_observer) as observe:
                        if entry == 'world':
                            result = core.process(frame(), index, index * 33., **world_arguments(matrix))
                        else:
                            parents, targets = {}, {}
                            for region_id, x in zip(REGION_IDS, (160., 70., 250.)):
                                parents[region_id] = priors(x + pan, -280., 520.)['center_midline']
                                targets[region_id] = priors(x + pan, -30., 270.)['center_midline']
                            result = core.process_projected(frame(), index, index * 33.,
                                parent_priors=parents, priors=targets)
                    with self.subTest(pan=pan):
                        self.assertEqual(observe.call_count, len(visible_ids))
                        self.assertEqual(tuple(r.region_id for r in result.regions), tuple(REGION_IDS))
                        for region in result.regions:
                            if region.region_id in visible_ids:
                                self.assertEqual(region.status, 'protected')
                                self.assertEqual((region.bbox[1], region.bbox[3]), (0, SHAPE[0]))
                                self.assertTrue(region.protection_alpha[0].any())
                                self.assertTrue(region.protection_alpha[-1].any())
                            else:
                                self.assertEqual(region.status, 'out_of_frame')
                                self.assertIsNone(region.bbox)
                                self.assertIsNone(region.protection_alpha)

    def test_independent_skips_visible_parent_with_offscreen_target(self):
        for entry in ('world', 'projected'):
            with self.subTest(entry=entry), frozen_segmenter(processing_mode='independent') as core, \
                    patch('white_line.full_line.observe_full_line', side_effect=exact_observer) as observe:
                if entry == 'world':
                    parents, targets = PARENTS.copy(), CHILDREN.copy()
                    parents[1, 1, 1] = 10.
                    targets[1, :, 1] = [7., 9.]
                    result = core.process(frame(), 0, 0., world_to_image=H,
                        parent_segments_world=parents, segments_world=targets)
                else:
                    parents, targets = {}, {}
                    for region_id, x in zip(REGION_IDS, (160., 70., 250.)):
                        parents[region_id] = priors(x, 40., 320.)['center_midline']
                        targets[region_id] = priors(x)['center_midline']
                    targets['left_penalty_front'] = priors(70., 260., 300.)['center_midline']
                    result = core.process_projected(frame(), 0, 0., parent_priors=parents, priors=targets)
                self.assertEqual([round(call.args[1].p0[0]) for call in observe.call_args_list], [160, 250])
                hidden = result.regions[1]
                self.assertEqual(hidden.status, 'out_of_frame')
                self.assertIsNone(hidden.protection_alpha)
                self.assertFalse(hidden.diagnostics['protection']['parent_updated'])

    def test_parent_observed_while_child_outside_then_history_reused(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        parent = priors(y0=-50., y1=300.)
        child_offscreen = priors(y0=260., y1=290.)
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=4.)) as observer:
            first = segmenter.process_projected(frame(), 0, 0., priors=child_offscreen, parent_priors=parent)
        self.assertEqual(observer.call_count, 1)
        self.assertIsNone(first.regions[0].bbox)
        self.assertEqual(first.compose_protection_alpha().sum(), 0.)
        self.assertTrue(first.regions[0].diagnostics["protection"]["parent_updated"])
        self.assertIn("center_midline", segmenter._history)
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            second = segmenter.process_projected(frame(), 1, 33., priors=priors(), parent_priors=parent, motion_h=np.eye(3))
        self.assertTrue(second.diagnostics["parents"]["center_midline"]["history_used"])
        self.assertGreater(second.regions[0].protection_geometry.midpoint[0], 162.)

    def test_child_only_ablation_receives_no_hidden_parent_context(self):
        scopes = []
        def recording(image, prior, **kwargs):
            scopes.append(prior.length)
            return observation(prior)
        full = FullLineSegmenter(estimate_motion=False)
        child = FullLineSegmenter(estimate_motion=False, child_only=True)
        with patch("white_line.full_line.observe_full_line", side_effect=recording):
            full.process_projected(frame(), 0, 0., priors=priors(), parent_priors=priors(y0=20., y1=220.))
            child.process_projected(frame(), 0, 0., priors=priors(), parent_priors=priors(y0=20., y1=220.))
        self.assertEqual(scopes, [200., 60.])

    def test_alpha_is_finite_child_not_full_parent_or_crop(self):
        segmenter = FullLineSegmenter(estimate_motion=False, margin_px=0., feather_px=0., end_margin_px=0.,
                                      inside_feather_px=0.)
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            result = segmenter.process_projected(frame(), 0, 0., priors=priors(y0=90., y1=150.), parent_priors=priors(y0=20., y1=220.))
        alpha = result.compose_protection_alpha()
        self.assertEqual(alpha[:90].sum(), 0.)
        self.assertEqual(alpha[151:].sum(), 0.)
        self.assertEqual(alpha[:, :158].sum(), 0.)
        np.testing.assert_array_equal(alpha[90:151, 160], 1.)

    def test_limited_rotation_preserves_child_length_and_bounds_endpoint_displacement(self):
        segmenter = FullLineSegmenter(estimate_motion=False, max_offset_px=16.)
        child = priors(y0=-300., y1=600.)
        parent = priors(y0=-600., y1=840.)
        rotation = np.vstack((cv2.getRotationMatrix2D((160., 120.), 4., 1.), [0., 0., 1.]))
        def rotated(image, prior, **kwargs):
            result = observation(prior)
            result.geometry = prior.transformed(rotation)
            return result
        with patch("white_line.full_line.observe_full_line", side_effect=rotated):
            result = segmenter.process_projected(frame(), 0, 0., priors=child, parent_priors=parent)
        region = result.regions[0]
        self.assertTrue(region.diagnostics["protection"]["child_correction_limited"])
        self.assertAlmostEqual(region.protection_geometry.length, region.raw_protection_geometry.length, places=9)
        raw = np.array(child["center_midline"]["endpoints"])
        corrected = np.stack((region.protection_geometry.p0, region.protection_geometry.p1))
        self.assertLessEqual(float(np.linalg.norm(corrected - raw, axis=1).max()), 16. + 1e-9)
        self.assertGreater(float(np.linalg.norm(corrected - raw, axis=1).max()), 10.)

    def test_closeup_wide_rotated_band_is_not_clipped_by_original_crop(self):
        image = np.full((240, 1200, 3), (25, 80, 30), np.uint8)
        matrix = np.array([[5000., 0., 600.], [0., 20., 120.], [0., 0., 1.]])
        children = CHILDREN.copy()
        children[:, :, 1] = [-.5, .5]
        segmenter = frozen_segmenter()
        rotation = np.vstack((cv2.getRotationMatrix2D((600., 120.), 8., 1.), [0., 0., 1.]))
        def rotated(image, prior, **kwargs):
            result = observation(prior)
            result.geometry = prior.transformed(rotation)
            return result
        with patch("white_line.full_line.observe_full_line", side_effect=rotated):
            result = segmenter.process(image, 0, 0., world_to_image=matrix,
                                       parent_segments_world=PARENTS, segments_world=children)
        region = result.regions[0]
        self.assertAlmostEqual(region.protection_geometry.width, 600.)
        expected = protection_alpha(image.shape[:2], region.protection_geometry,
            margin_px=segmenter.margin_px, feather_px=segmenter.feather_px,
            end_margin_px=segmenter.end_margin_px, policy=segmenter.protection_policy,
            inside_feather_px=segmenter.inside_feather_px)
        np.testing.assert_allclose(result.compose_protection_alpha(), expected, rtol=0, atol=1e-6)
        # The visible rotated side boundary reaches past the old endpoint crop.
        self.assertGreater(float(expected[:88].sum() + expected[153:].sum()), 0.)
        self.assertLess(region.bbox[1], 88)
        self.assertGreater(region.bbox[3], 153)

    def test_pan_alignment_avoids_lag_and_keeps_world_width(self):
        segmenter = frozen_segmenter()
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            first = segmenter.process(frame(), 0, 0., **world_arguments())
        shift = np.array([[1., 0., 12.], [0., 1., 5.], [0., 0., 1.]])
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            second = segmenter.process(frame(), 1, 33., **world_arguments(shift @ H), motion_h=shift)
        for a, b in zip(first.regions, second.regions):
            np.testing.assert_allclose(b.protection_geometry.midpoint, a.protection_geometry.midpoint + [12., 5.], atol=1e-10)
            self.assertAlmostEqual(a.protection_geometry.width, b.protection_geometry.width)
        self.assertEqual(segmenter.width_profile["widths_world"], dict.fromkeys(REGION_IDS, .12))

    def test_missing_observation_holds_aligned_position_through_250ms_then_decays(self):
        segmenter = frozen_segmenter()
        profile = segmenter.width_profile
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
            first = segmenter.process(frame(), 0, 0., **world_arguments())
        expected = [region.protection_geometry.midpoint.copy() for region in first.regions]
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            # Calibration jitters, while the supplied independent image motion
            # says the actual scene has remained stationary.
            for index, jitter in enumerate((1., -2., 2., -3., 3.), start=1):
                matrix = H.copy()
                matrix[0, 2] += jitter
                result = segmenter.process(frame(), index, 50. * index,
                    **world_arguments(matrix), motion_h=np.eye(3))
                for region, center in zip(result.regions, expected):
                    np.testing.assert_allclose(region.protection_geometry.midpoint, center, atol=1e-10)
                    detail = result.diagnostics["parents"][region.region_id]
                    self.assertTrue(detail["holding_missing_observation"])
                    self.assertFalse(detail["observation_used"])
                    self.assertEqual(detail["observation_age_ms"], 50. * index)
            after = segmenter.process(frame(), 6, 300., **world_arguments(), motion_h=np.eye(3))
            later = segmenter.process(frame(), 7, 350., **world_arguments(), motion_h=np.eye(3))
        center_after = after.regions[0].protection_geometry.midpoint[0]
        center_later = later.regions[0].protection_geometry.midpoint[0]
        self.assertGreater(center_after, 160.)
        self.assertLess(center_after, 165.)
        self.assertGreater(center_later, 160.)
        self.assertLess(center_later, center_after)
        self.assertFalse(after.diagnostics["parents"][REGION_IDS[0]]["holding_missing_observation"])
        self.assertEqual(after.diagnostics["parents"][REGION_IDS[0]]["observation_age_ms"], 300.)
        self.assertEqual(segmenter.width_profile, profile)

    def test_observation_recovery_ends_hold_and_restarts_age_from_new_evidence(self):
        segmenter = frozen_segmenter()
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
            segmenter.process(frame(), 0, 0., **world_arguments())
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            held = segmenter.process(frame(), 1, 50., **world_arguments(), motion_h=np.eye(3))
        self.assertTrue(held.diagnostics["parents"][REGION_IDS[0]]["holding_missing_observation"])
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=-3.)):
            recovered = segmenter.process(frame(), 2, 100., **world_arguments(), motion_h=np.eye(3))
        detail = recovered.diagnostics["parents"][REGION_IDS[0]]
        self.assertTrue(detail["observation_used"])
        self.assertFalse(detail["holding_missing_observation"])
        self.assertEqual(detail["observation_age_ms"], 0.)
        recovered_center = recovered.regions[0].protection_geometry.midpoint.copy()
        self.assertGreater(recovered_center[0], 157.)
        self.assertLess(recovered_center[0], 165.)
        matrix = H.copy()
        matrix[0, 2] -= 3.
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            held_again = segmenter.process(frame(), 3, 150., **world_arguments(matrix), motion_h=np.eye(3))
        np.testing.assert_allclose(held_again.regions[0].protection_geometry.midpoint, recovered_center, atol=1e-10)
        self.assertEqual(held_again.diagnostics["parents"][REGION_IDS[0]]["observation_age_ms"], 50.)
        self.assertTrue(held_again.diagnostics["parents"][REGION_IDS[0]]["holding_missing_observation"])

    def test_history_without_reliable_image_evidence_cannot_start_hold(self):
        segmenter = frozen_segmenter()
        matrix = H.copy()
        matrix[0, 2] += 2.
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            segmenter.process(frame(), 0, 0., **world_arguments())
            result = segmenter.process(frame(), 1, 50., **world_arguments(matrix), motion_h=np.eye(3))
        detail = result.diagnostics["parents"][REGION_IDS[0]]
        self.assertTrue(detail["history_used"])
        self.assertFalse(detail["holding_missing_observation"])
        self.assertIsNone(detail["observation_age_ms"])
        # A prior-only frame is not allowed to become permanently stationary
        # merely because a geometry object was stored in history.
        self.assertGreater(result.regions[0].protection_geometry.midpoint[0], 160.)

    def test_zero_hold_duration_retains_explicit_immediate_fallback(self):
        segmenter = frozen_segmenter(observation_hold_ms=0.)
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
            segmenter.process(frame(), 0, 0., **world_arguments())
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            result = segmenter.process(frame(), 1, 50., **world_arguments(), motion_h=np.eye(3))
        detail = result.diagnostics["parents"][REGION_IDS[0]]
        self.assertFalse(detail["holding_missing_observation"])
        self.assertEqual(detail["observation_age_ms"], 50.)
        self.assertGreater(result.regions[0].protection_geometry.midpoint[0], 160.)
        self.assertLess(result.regions[0].protection_geometry.midpoint[0], 165.)

    def test_missing_motion_breaks_hold_evidence_chain(self):
        segmenter = FullLineSegmenter(estimate_motion=False)
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
            segmenter.process_projected(frame(), 0, 0., priors=priors())
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            # Direct image priors have no calibration-derived fallback motion.
            interrupted = segmenter.process_projected(frame(), 1, 50., priors=priors(x=162.))
            subsequent = segmenter.process_projected(frame(), 2, 100., priors=priors(x=160.), motion_h=np.eye(3))
        self.assertAlmostEqual(interrupted.regions[0].protection_geometry.midpoint[0], 162.)
        detail = subsequent.diagnostics["parents"][REGION_IDS[0]]
        self.assertFalse(detail["holding_missing_observation"])
        self.assertIsNone(detail["observation_age_ms"])
        self.assertLess(subsequent.regions[0].protection_geometry.midpoint[0], 162.)

    def test_rejected_motion_history_cannot_resume_hold_without_new_evidence(self):
        segmenter = frozen_segmenter()
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
            segmenter.process(frame(), 0, 0., **world_arguments())
        far_prior = H.copy()
        far_prior[0, 2] = 130.
        nearby_prior = H.copy()
        nearby_prior[0, 2] = 132.
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            rejected = segmenter.process(frame(), 1, 50., **world_arguments(far_prior), motion_h=np.eye(3))
            subsequent = segmenter.process(frame(), 2, 100., **world_arguments(nearby_prior), motion_h=np.eye(3))
        self.assertEqual(rejected.diagnostics["parents"][REGION_IDS[0]]["history_rejected"],
                         "large_projection_motion_disagreement")
        self.assertAlmostEqual(rejected.regions[0].protection_geometry.midpoint[0], 130.)
        detail = subsequent.diagnostics["parents"][REGION_IDS[0]]
        self.assertTrue(detail["history_used"])
        self.assertFalse(detail["holding_missing_observation"])
        self.assertIsNone(detail["observation_age_ms"])
        self.assertGreater(subsequent.regions[0].protection_geometry.midpoint[0], 130.)

    def test_cut_resets_position_history_but_retains_frozen_width_profile(self):
        segmenter = frozen_segmenter()
        profile = segmenter.width_profile
        with patch("white_line.full_line.observe_full_line", side_effect=lambda image, prior, **kwargs: observation(prior, dx=5.)):
            segmenter.process(frame(), 0, 0., **world_arguments())
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            result = segmenter.process(frame(), 1, 33., **world_arguments(), force_cut=True, motion_h=np.eye(3))
        self.assertEqual(result.diagnostics["reset_reason"], "forced_cut")
        self.assertTrue(all(not row["history_used"] for row in result.diagnostics["parents"].values()))
        self.assertTrue(all(not row["holding_missing_observation"] for row in result.diagnostics["parents"].values()))
        self.assertTrue(all(row["observation_age_ms"] is None for row in result.diagnostics["parents"].values()))
        self.assertAlmostEqual(result.regions[0].protection_geometry.midpoint[0], 160.)
        self.assertEqual(segmenter.width_profile, profile)
        matrix = H.copy()
        matrix[0, 2] += 2.
        with patch("white_line.full_line.observe_full_line", side_effect=empty_observer):
            following = segmenter.process(frame(), 2, 66., **world_arguments(matrix), motion_h=np.eye(3))
        self.assertFalse(following.diagnostics["parents"][REGION_IDS[0]]["holding_missing_observation"])
        self.assertIsNone(following.diagnostics["parents"][REGION_IDS[0]]["observation_age_ms"])
        self.assertGreater(following.regions[0].protection_geometry.midpoint[0], 160.)
        self.assertEqual(segmenter.width_profile, profile)

    def test_bad_inputs_are_atomic_and_same_valid_frame_can_be_retried(self):
        segmenter = frozen_segmenter()
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            segmenter.process(frame(), 0, 0., **world_arguments())
            for bad in ({"motion_h": np.zeros((3, 3))}, {"calibration_confidence": np.nan},
                        {"occlusion_mask": np.zeros((10, 10))}):
                history = {key: value.to_dict() for key, value in segmenter._history.items()}
                with self.assertRaises(ValueError):
                    segmenter.process(frame(), 1, 33., **world_arguments(), **bad)
                self.assertEqual(segmenter._frame_id, 0)
                self.assertEqual(history, {key: value.to_dict() for key, value in segmenter._history.items()})
            result = segmenter.process(frame(), 1, 33., **world_arguments())
        self.assertEqual(result.frame_id, 1)

    def test_downstream_observer_failure_does_not_commit_partial_parent_history(self):
        segmenter = frozen_segmenter()
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            segmenter.process(frame(), 0, 0., **world_arguments())
        original = {key: value.to_dict() for key, value in segmenter._history.items()}
        calls = []
        def fail_second(image, prior, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("controlled observer failure")
            return observation(prior, dx=8.)
        with patch("white_line.full_line.observe_full_line", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "controlled"):
                segmenter.process(frame(), 1, 33., **world_arguments())
        self.assertEqual(segmenter._frame_id, 0)
        self.assertEqual(original, {key: value.to_dict() for key, value in segmenter._history.items()})
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            segmenter.process(frame(), 1, 33., **world_arguments())

    def test_output_arrays_geometries_and_profiles_do_not_alias_state(self):
        segmenter = frozen_segmenter()
        with patch("white_line.full_line.observe_full_line", side_effect=exact_observer):
            first = segmenter.process(frame(), 0, 0., **world_arguments())
            saved = first.regions[0].protection_alpha.copy()
            second = segmenter.process(frame(), 1, 33., **world_arguments(), motion_h=np.eye(3))
        np.testing.assert_array_equal(first.regions[0].protection_alpha, saved)
        second.regions[0].protection_geometry.p0[:] = -999
        second.regions[0].projected_endpoints[:] = -999
        second.diagnostics["width_profile"]["widths_world"][REGION_IDS[0]] = .17
        self.assertGreater(segmenter._history[REGION_IDS[0]].p0[0], 0)
        self.assertEqual(segmenter.width_profile["widths_world"][REGION_IDS[0]], .12)
        combined = second.compose_protection_alpha()
        combined[:] = 0
        self.assertGreater(second.regions[0].protection_alpha.sum(), 0)

    def test_invalid_template_containment_rejected_before_observation(self):
        segmenter = frozen_segmenter()
        bad_children = CHILDREN.copy()
        bad_children[0, 0, 1] = -8.
        with patch("white_line.full_line.observe_full_line") as observer:
            with self.assertRaisesRegex(ValueError, "finite subsegment"):
                segmenter.process(frame(), 0, 0., world_to_image=H, parent_segments_world=PARENTS, segments_world=bad_children)
            observer.assert_not_called()
        bad_children = CHILDREN.copy()
        bad_children[0, :, 0] += .1
        with self.assertRaisesRegex(ValueError, "finite subsegment"):
            segmenter.process(frame(), 0, 0., world_to_image=H, parent_segments_world=PARENTS, segments_world=bad_children)
        self.assertIsNone(segmenter._frame_id)
        with self.assertRaisesRegex(ValueError, "Image child"):
            FullLineSegmenter().process_projected(frame(), 0, 0., priors=priors(x=161.), parent_priors=priors(x=160., y0=20., y1=220.))

    def test_frozen_profile_identity_and_ownership(self):
        profile = MatchWidthCalibrator(match_id="game-a").freeze(.12)
        with self.assertRaisesRegex(ValueError, "different match"):
            FullLineSegmenter(match_id="game-b", width_profile=profile)
        segmenter = FullLineSegmenter(match_id="game-a", width_profile=profile)
        profile["widths_world"][REGION_IDS[0]] = .17
        self.assertEqual(segmenter.width_profile["widths_world"][REGION_IDS[0]], .12)

    def test_frozen_protection_source_has_all_nineteen_original_hashes(self):
        root = Path(__file__).resolve().parents[2] / "white_line/baselines/protection_v1"
        manifest = json.loads((root / "SNAPSHOT.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["source_tag"], "protection-alpha-v1")
        self.assertEqual(len(manifest["files"]), 19)
        for name, expected in manifest["files"].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected, name)

    def test_frozen_protection_baseline_still_matches_original_outputs(self):
        from white_line.baselines.protection_v1.protection import ProtectedWhiteLineSegmenter as Frozen
        for direct in (False, True):
            old = ProtectedWhiteLineSegmenter(estimate_motion=False)
            frozen = Frozen(estimate_motion=False)
            for index in range(3):
                arguments = dict(frame_id=index, timestamp_ms=index * 33., motion_h=np.eye(3))
                if direct:
                    arguments["priors"] = priors(x=160. + index)
                    a, b = old.process_projected(frame(), **arguments), frozen.process_projected(frame(), **arguments)
                else:
                    arguments.update(world_to_image=H, segments_world=CHILDREN)
                    a, b = old.process(frame(), **arguments), frozen.process(frame(), **arguments)
                np.testing.assert_array_equal(a.compose_protection_alpha(), b.compose_protection_alpha())
                for ar, br in zip(a.regions, b.regions):
                    self.assertEqual(ar.bbox, br.bbox)
                    for name in ("protection_alpha", "raw_protection_alpha", "visible_mask", "visible_confidence"):
                        left, right = getattr(ar, name), getattr(br, name)
                        if left is None:
                            self.assertIsNone(right)
                        else:
                            np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
