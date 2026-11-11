"""Stable finite original-video protection, independent of paint visibility.

The calibrated visible-pixel pipeline remains unchanged. Protection keeps the
original pixels, including missing paint and occluders; it never paints white.
No image-threshold holes or pixel-confidence multiplication enter this alpha.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import cv2
import numpy as np

from .calibrated_pipeline import CalibratedWhiteLineSegmenter, CalibratedFrameResult, CalibratedRegionResult
from .observations import LineGeometry
from .projected_regions import (REGION_IDS, ProjectedRegion, _clip_segment,
    project_regions, project_regions_from_camera, target_extent_mask)
from .motion import estimate_background_motion, validate_homography
from .baselines.calibrated_v1.calibrated_pipeline import (
    CalibratedWhiteLineSegmenter as FrozenSegmenter, _refine_finite_line, _finite_band)
from .baselines.calibrated_v1.soft_visibility import SoftVisibilityEstimator, PixelEvidence
from .baselines.calibrated_v1.pixel_temporal import fuse_confidence


@dataclass
class ProtectedRegionResult(CalibratedRegionResult):
    protection_alpha: np.ndarray | None = None
    raw_protection_alpha: np.ndarray | None = None
    protection_geometry: LineGeometry | None = None
    raw_protection_geometry: LineGeometry | None = None


@dataclass
class ProtectedFrameResult(CalibratedFrameResult):
    def compose_protection_alpha(self):
        """Independent float32 full-frame max union, with no extra feathering."""
        alpha = np.zeros(self.frame_shape[:2], np.float32)
        for region in self.regions:
            if region.bbox is not None and region.protection_alpha is not None:
                x0, y0, x1, y1 = region.bbox
                np.maximum(alpha[y0:y1, x0:x1], region.protection_alpha,
                           out=alpha[y0:y1, x0:x1])
        return alpha


def protection_alpha(shape, geometry, *, margin_px=.75, feather_px=1., end_margin_px=1.,
                     policy='expanded', inside_feather_px=.5):
    """Rasterize finite geometric protection, independent of pixel appearance.

    The compatible ``expanded`` default keeps the original margin and outside
    feather. ``strict`` requires all three expansion options to be zero: its
    smoothstep lies wholly INSIDE the supplied width and finite endpoints.
    Thin or short geometry is never widened to create an opaque interior.
    Integer locations are pixel centres; neither policy is a visibility label.
    """
    for value in (margin_px, feather_px, end_margin_px):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Protection margins must be finite and nonnegative')
    if policy not in ('expanded', 'strict'):
        raise ValueError('Protection policy must be expanded or strict')
    try:
        if not math.isfinite(inside_feather_px) or inside_feather_px < 0:
            raise ValueError('Inside feather must be finite and nonnegative')
    except TypeError as error:
        raise ValueError('Inside feather must be finite and nonnegative') from error
    if policy == 'strict' and any(value != 0 for value in (margin_px, feather_px, end_margin_px)):
        raise ValueError('Strict protection requires margin_px=feather_px=end_margin_px=0')
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    dx, dy = xx - geometry.p0[0], yy - geometry.p0[1]
    along = dx * geometry.direction[0] + dy * geometry.direction[1]
    normal = np.abs(dx * geometry.normal[0] + dy * geometry.normal[1])
    widths = geometry.width0 + np.clip(along / geometry.length, 0., 1.) * (
        geometry.width1 - geometry.width0)
    distance = np.maximum(normal - .5 * widths - margin_px,
        np.maximum(-along - end_margin_px, along - geometry.length - end_margin_px))
    if policy == 'strict':
        if inside_feather_px == 0:
            return (distance <= 0).astype(np.float32)
        x = np.clip(-distance / inside_feather_px, 0., 1.)
        return (x * x * (3. - 2. * x)).astype(np.float32)
    if feather_px == 0:
        return (distance <= 0).astype(np.float32)
    x = np.clip(distance / feather_px, 0., 1.)
    return (1. - x * x * (3. - 2. * x)).astype(np.float32)


def regions_from_priors(frame_shape, priors, *, padding=(50, 70)):
    """Direct full-image endpoint observations; no fictitious camera matrix.

    Missing fixed IDs are returned as unavailable. Widths are full paint widths
    at the endpoints, in image pixels. Extra ROI context is not protected.
    """
    if not isinstance(priors, dict) or not set(priors).issubset(REGION_IDS):
        raise ValueError('priors must map fixed REGION_IDS to endpoint/width records')
    height, width = frame_shape[:2]
    pad = np.asarray(padding, np.float64)
    if pad.shape != (2,) or not np.isfinite(pad).all() or np.any(pad < 0):
        raise ValueError('padding must contain two finite nonnegative values')
    regions = []
    for region_id in REGION_IDS:
        if region_id not in priors:
            regions.append(ProjectedRegion(region_id, None, None, None,
                'out_of_frame', {'reason': 'no_supplied_target', 'source': 'direct_image_prior'}))
            continue
        item = priors[region_id]
        points = np.asarray(item['endpoints'], np.float64)
        widths = np.asarray(item['widths'], np.float64)
        uncertainty = float(item.get('uncertainty_px', 2.))
        if (points.shape != (2, 2) or widths.shape != (2,) or
                not np.isfinite(points).all() or not np.isfinite(widths).all() or
                np.any(widths <= 0) or np.any(widths > 64) or
                not math.isfinite(uncertainty) or uncertainty < 0):
            raise ValueError('Direct endpoints/widths/uncertainty must be finite and valid')
        geometry = LineGeometry(*points, *widths)
        radius = .5 * max(widths)
        visible = _clip_segment(points, -radius, -radius,
                                width - 1 + radius, height - 1 + radius)
        diagnostics = dict(source='direct_image_prior', uncertainty_px=uncertainty,
                           projected_length_px=geometry.length)
        bbox = None
        if visible is not None:
            extra = radius * np.abs(geometry.normal) + pad
            low = np.clip(np.floor(visible.min(0) - extra), [0, 0], [width, height]).astype(int)
            high = np.clip(np.ceil(visible.max(0) + extra + 1), [0, 0], [width, height]).astype(int)
            if np.all(high - low >= 2):
                bbox = tuple(map(int, (*low, *high)))
        regions.append(ProjectedRegion(region_id, bbox, points.copy(), widths.copy(),
            'ok' if bbox is not None else 'out_of_frame', diagnostics))
    return regions


class ProtectedWhiteLineSegmenter:
    """Calibrated visible masks plus a separate stable original-video alpha.

    ``process`` preserves the previous calibrated visible pipeline exactly.
    ``process_projected`` uses supplied image endpoints and the frozen pixel
    estimator/fuser for ROI-only diagnostics; it does not claim camera recovery.
    All methods are sequential, one instance per stream. Independent background
    motion can be supplied; otherwise a single bounded thumbnail flow is shared.
    """
    def __init__(self, *, margin_px=.75, feather_px=1., end_margin_px=1.,
                 geometry_tau_ms=100., width_tau_ms=250.,
                 min_observation_quality=.35, min_calibration_quality=.5,
                 estimate_motion=True, motion_max_edge=480, temporal=True,
                 max_gap_ms=250., **visible_options):
        values = (margin_px, feather_px, end_margin_px, geometry_tau_ms, width_tau_ms,
                  min_observation_quality, min_calibration_quality, max_gap_ms)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError('Protection settings must be finite and nonnegative')
        if min(geometry_tau_ms, width_tau_ms, max_gap_ms) <= 0 or max(
                min_observation_quality, min_calibration_quality) > 1:
            raise ValueError('Positive time constants and quality scores in [0,1] required')
        if not isinstance(motion_max_edge, int) or motion_max_edge < 32:
            raise ValueError('motion_max_edge must be an integer >= 32')
        self.margin_px, self.feather_px, self.end_margin_px = margin_px, feather_px, end_margin_px
        self.geometry_tau_ms, self.width_tau_ms = geometry_tau_ms, width_tau_ms
        self.min_observation_quality = min_observation_quality
        self.min_calibration_quality = min_calibration_quality
        self.estimate_motion, self.motion_max_edge = bool(estimate_motion), motion_max_edge
        self.temporal, self.max_gap_ms = bool(temporal), max_gap_ms
        self.visible = CalibratedWhiteLineSegmenter(temporal=temporal, max_gap_ms=max_gap_ms, **visible_options)
        # A width cap of min(64,max(2.5*w,w+4)) adds at most 19.2 pixels
        # per side over the raw width. Include bounded endpoint corrections and
        # the entire outside feather, without changing the old visibility bbox.
        minimum_padding = math.ceil(self.visible.max_offset_px + 19.2 +
                                    margin_px + feather_px + end_margin_px)
        if min(self.visible.padding) < minimum_padding:
            raise ValueError(f'Protection requires padding >= {minimum_padding} px on both axes')
        # Frozen components are only used by the endpoint-only diagnostic path.
        self._direct_model = FrozenSegmenter(temporal=temporal, max_gap_ms=max_gap_ms, **visible_options)
        self._estimator = self._direct_model.estimator
        self.reset()

    def reset(self):
        self.visible.reset()
        self._history = {}
        self._direct_history = {}
        self._previous_small = self._previous_allowed = None
        self._frame_id = self._timestamp_ms = self._scene_id = self._shape = self._mode = None

    def _validate(self, frame, frame_id, timestamp_ms, scene_id, force_cut, mode, occlusion, quality):
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 2):
            raise ValueError('frame must be nonempty uint8 HxWx3 BGR')
        if isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, (int, np.integer)):
            raise ValueError('frame_id must be an integer')
        if not math.isfinite(timestamp_ms) or timestamp_ms < 0 or not isinstance(scene_id, str) or not scene_id:
            raise ValueError('Nonnegative timestamp and nonempty scene_id required')
        if not math.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError('calibration_confidence must be in [0,1]')
        if occlusion is not None and (not isinstance(occlusion, np.ndarray) or
                occlusion.shape != frame.shape[:2] or not np.isfinite(occlusion).all()):
            raise ValueError('occlusion_mask must be finite full-frame HxW')
        reason = ''
        if self._frame_id is None: reason = 'first_frame'
        elif force_cut: reason = 'forced_cut'
        elif scene_id != self._scene_id: reason = 'scene_changed'
        elif tuple(frame.shape) != self._shape: reason = 'shape_changed'
        elif mode != self._mode: reason = 'input_mode_changed'
        if not reason and (frame_id <= self._frame_id or timestamp_ms <= self._timestamp_ms):
            raise ValueError('Frame ID and timestamp must strictly increase in a scene')
        dt = 0. if reason else timestamp_ms - self._timestamp_ms
        if not reason and dt > self.max_gap_ms: reason = 'timestamp_gap'
        return reason, dt

    def _motion(self, frame, occlusion, reset, supplied, fallback):
        started = perf_counter()
        small = allowed = None
        # Explicit external-motion mode has no consumer for image thumbnails.
        # Return empty image state so the successful frame commit also clears
        # any history retained before estimation was disabled. Keep producing
        # thumbnails when estimation is enabled even on supplied-motion frames:
        # a following frame may need to estimate its motion from this one.
        if self.estimate_motion:
            height, width = frame.shape[:2]
            scale = min(1., self.motion_max_edge / max(height, width))
            size = (max(2, round(width * scale)), max(2, round(height * scale)))
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            allowed = None if occlusion is None else cv2.resize(
                (occlusion == 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        matrix, source, quality = None, 'none', 0.
        detail = {}
        if not reset and self.temporal:
            if supplied is not None:
                matrix, source, quality = supplied, 'supplied_independent_motion', 1.
            elif self.estimate_motion and self._previous_small is not None:
                estimate = estimate_background_motion(self._previous_small, small,
                    self._previous_allowed, allowed, max_edge=self.motion_max_edge)
                detail = estimate.to_dict()
                if estimate.valid and estimate.confidence >= .25:
                    sx, sy = size[0] / width, size[1] / height
                    resize = np.array([[sx, 0., (sx - 1.) / 2.],
                                       [0., sy, (sy - 1.) / 2.], [0., 0., 1.]])
                    matrix = np.linalg.inv(resize) @ estimate.matrix @ resize
                    source, quality = 'independent_background_lk', estimate.confidence
            if matrix is None and fallback is not None:
                matrix, source, quality = fallback, 'calibration_fallback', 1.
        return matrix, None if small is None else small.copy(), None if allowed is None else allowed.copy(), dict(
            source=source, quality=quality, estimate=detail,
            elapsed_ms=(perf_counter() - started) * 1000.,
            calibration_jitter_independently_observed=source in (
                'supplied_independent_motion', 'independent_background_lk'))

    def process(self, frame_bgr, frame_id, timestamp_ms, *, world_to_image=None,
                K=None, w2c=None, scene_id='default', occlusion_mask=None,
                force_cut=False, calibration_confidence=1., segments_world=None,
                motion_h=None):
        started = perf_counter()
        reset, dt = self._validate(frame_bgr, frame_id, timestamp_ms, scene_id,
            force_cut, 'calibrated', occlusion_mask, calibration_confidence)
        supplied = None if motion_h is None else validate_homography(motion_h)
        # Projection validation happens before either processor consumes a frame.
        options = dict(padding=self.visible.padding, physical_line_width=self.visible.physical_line_width,
                       segments=segments_world)
        projected = (project_regions(frame_bgr.shape, world_to_image, **options)
                     if world_to_image is not None else
                     project_regions_from_camera(frame_bgr.shape, K, w2c, **options))
        previous_visible = self.visible.__dict__.copy()  # Old arrays are never mutated.
        try:
            mark = perf_counter()
            result = self.visible.process(frame_bgr, frame_id, timestamp_ms,
                world_to_image=world_to_image, K=K, w2c=w2c, scene_id=scene_id,
                occlusion_mask=occlusion_mask, force_cut=force_cut or bool(reset),
                calibration_confidence=calibration_confidence, segments_world=segments_world)
            visible_ms = (perf_counter() - mark) * 1000.
            if result.diagnostics['reset_reason']:
                reset = result.diagnostics['reset_reason']
            fallback = result.diagnostics.get('motion_h')
            if fallback is not None: fallback = np.asarray(fallback, np.float64)
            motion, small, allowed, motion_info = self._motion(frame_bgr, occlusion_mask,
                reset, supplied, fallback)
            output, history = self._protect(result, projected, dt, reset, motion,
                                            calibration_confidence, motion_info)
        except Exception:
            self.visible.__dict__.clear()
            self.visible.__dict__.update(previous_visible)
            raise
        self._commit(frame_bgr, frame_id, timestamp_ms, scene_id, 'calibrated',
                     history, {}, small, allowed)
        output.timings_ms['visible_total'] = visible_ms
        output.timings_ms['total'] = (perf_counter() - started) * 1000.
        output.timings_ms['protection_extra'] = output.timings_ms['total'] - visible_ms
        return output

    def process_projected(self, frame_bgr, frame_id, timestamp_ms, *, priors,
                          motion_h=None, scene_id='default', force_cut=False,
                          occlusion_mask=None, calibration_confidence=1.):
        started = perf_counter()
        reset, dt = self._validate(frame_bgr, frame_id, timestamp_ms, scene_id,
            force_cut, 'direct_image_priors', occlusion_mask, calibration_confidence)
        supplied = None if motion_h is None else validate_homography(motion_h)
        mark = perf_counter()
        projected = regions_from_priors(frame_bgr.shape, priors, padding=self.visible.padding)
        projection_ms = (perf_counter() - mark) * 1000.
        motion, small, allowed, motion_info = self._motion(frame_bgr, occlusion_mask,
            reset, supplied, None)
        mark = perf_counter()
        result, direct_history = self._direct_visible(frame_bgr, projected, frame_id,
            timestamp_ms, scene_id, reset, dt, motion, occlusion_mask,
            calibration_confidence, motion_info['quality'])
        visible_ms = (perf_counter() - mark) * 1000. + projection_ms
        output, history = self._protect(result, projected, dt, reset, motion,
                                        calibration_confidence, motion_info)
        self._commit(frame_bgr, frame_id, timestamp_ms, scene_id, 'direct_image_priors',
                     history, direct_history, small, allowed)
        output.timings_ms['visible_total'] = visible_ms
        output.timings_ms['total'] = (perf_counter() - started) * 1000.
        output.timings_ms['protection_extra'] = output.timings_ms['total'] - visible_ms
        output.diagnostics['visibility_baseline'] = 'frozen_calibrated_v1_pixel_components_with_direct_priors'
        return output

    def _direct_visible(self, frame, projected, frame_id, timestamp, scene, reset,
                        dt, motion, occlusion, quality, motion_quality):
        regions, history = [], {}
        previous = {} if reset else self._direct_history
        for region in projected:
            base = dict(region_id=region.region_id, bbox=region.bbox, status=region.status,
                projected_endpoints=None if region.endpoints is None else region.endpoints.copy(),
                geometry=None, geometry_band=None, visible_mask=None, visible_confidence=None,
                search_band=None, target_extent=None, diagnostics=dict(region.diagnostics), timings_ms={})
            if region.bbox is None:
                regions.append(CalibratedRegionResult(**base)); continue
            x0, y0, x1, y1 = region.bbox
            crop = frame[y0:y1, x0:x1]
            blocked = None if occlusion is None else occlusion[y0:y1, x0:x1]
            prior = LineGeometry(*(region.endpoints - [x0, y0]), *region.widths)
            old = previous.get(region.region_id) if motion is not None else None
            prediction = None if old is None else old['geometry'].transformed(motion).translated(-x0, -y0)
            observed, observation = (None, dict(reason='refinement_disabled', confidence=0., support=0.))
            if self.visible.refine_geometry and quality > 0:
                observed, observation = _refine_finite_line(crop, prior, occlusion=blocked,
                    max_offset=self.visible.max_offset_px)
            geometry = self._direct_model._blend_residual(prior, observed, prediction, dt, observation)
            evidence = self._estimator.compute(crop, geometry, occlusion_mask=blocked,
                uncertainty_px=region.diagnostics.get('uncertainty_px', self.visible.uncertainty_px) + 4. * (1. - quality))
            extent = target_extent_mask(region, end_margin_px=self.visible.end_margin_px)
            permitted = extent != 0
            if blocked is not None: permitted &= blocked == 0
            if quality == 0: permitted[:] = False
            current = PixelEvidence(np.where(permitted, evidence.confidence, 0).astype(np.float32),
                np.where(permitted, evidence.search_mask, 0).astype(np.uint8),
                evidence.eligible & permitted, dict(evidence.diagnostics),
                None if evidence.structural_support is None else np.where(permitted, evidence.structural_support, 0).astype(np.float32))
            confidence, visible, fusion, age, pending = fuse_confidence(current,
                previous_confidence=None if old is None else old['confidence'],
                previous_mask=None if old is None else old['mask'],
                previous_weak_age=None if old is None else old['age'],
                previous_pending=None if old is None else old['pending'],
                roi_origin=(x0, y0), previous_origin=(0, 0) if old is None else old['origin'],
                motion_h=motion, dt_ms=dt, motion_quality=min(quality, motion_quality,
                    quality if old is None else old['calibration_quality']), return_pending=True)
            global_geometry = geometry.translated(x0, y0)
            if quality > 0 and self.temporal:
                history[region.region_id] = dict(geometry=LineGeometry(global_geometry.p0,
                    global_geometry.p1, global_geometry.width0, global_geometry.width1), confidence=confidence,
                    mask=visible, age=age, pending=pending, origin=(x0, y0), calibration_quality=quality)
            base.update(status='visible' if np.any(visible) else 'no_current_evidence',
                geometry=global_geometry, geometry_band=_finite_band(crop.shape[:2], geometry, extent),
                visible_mask=visible.copy(), visible_confidence=confidence.copy(),
                search_band=current.search_mask.copy(), target_extent=extent,
                diagnostics={**base['diagnostics'], 'observation': observation,
                    'spatial': current.diagnostics, 'temporal': fusion,
                    'visible_pixels': int(np.count_nonzero(visible))})
            regions.append(CalibratedRegionResult(**base))
        return CalibratedFrameResult(int(frame_id), float(timestamp), scene,
            tuple(frame.shape), regions, {}, {'reset_reason': reset}), history

    def _protect(self, result, projected, dt, reset, motion, quality, motion_info):
        history, regions = {}, []
        previous = {} if reset else self._history
        raster_ms = 0.
        for base, region in zip(result.regions, projected):
            item = ProtectedRegionResult(**vars(base))
            # Copy diagnostics, preserving visible output ownership/contracts.
            item.diagnostics = dict(base.diagnostics)
            if region.bbox is None:
                item.diagnostics['protection'] = {'status': region.status}
                regions.append(item); continue
            x0, y0, x1, y1 = region.bbox
            prior = LineGeometry(*region.endpoints, *np.clip(region.widths, 1., 64.))
            old = previous.get(region.region_id)
            predicted = None
            if old is not None and motion is not None and self.temporal:
                try: predicted = old.transformed(motion).aligned_to(prior)
                except ValueError: pass
            stable, detail = self._stable_geometry(prior, predicted,
                base.diagnostics.get('observation', {}), dt)
            mark = perf_counter()
            raster_options = dict(margin_px=self.margin_px, feather_px=self.feather_px,
                                  end_margin_px=self.end_margin_px)
            shape = (y1 - y0, x1 - x0)
            raw = protection_alpha(shape, prior.translated(-x0, -y0), **raster_options)
            alpha = protection_alpha(shape, stable.translated(-x0, -y0), **raster_options)
            raster_ms += (perf_counter() - mark) * 1000.
            if quality < self.min_calibration_quality:
                alpha.fill(0); raw.fill(0)
                detail['status'] = 'calibration_untrusted'
            else:
                detail['status'] = 'protected'
                if self.temporal: history[region.region_id] = LineGeometry(
                    stable.p0, stable.p1, stable.width0, stable.width1)
            item.protection_alpha, item.raw_protection_alpha = alpha, raw
            item.protection_geometry = stable
            item.raw_protection_geometry = prior
            item.diagnostics['protection'] = {**detail, 'core_pixels': int(np.count_nonzero(alpha == 1)),
                'equivalent_pixels': float(alpha.sum()), 'pixel_threshold_holes': False,
                'occlusion_subtracted': False, 'feather_only_outside_core': True,
                'margin_px': self.margin_px, 'feather_px': self.feather_px,
                'calibration_confidence': quality}
            regions.append(item)
        diagnostic = {**result.diagnostics, 'protection_motion': motion_info,
            'protection_reset_reason': reset, 'full_frame_history_copies': 0,
            'history_thumbnail_max_edge': self.motion_max_edge,
            'alpha_semantics': 'one_preserves_original_pixels_including_grass_and_foreground',
            'occlusion_union_required_in_compositor': True}
        return ProtectedFrameResult(result.frame_id, result.timestamp_ms, result.scene_id,
            result.frame_shape, regions, {**result.timings_ms, 'protection_raster': raster_ms,
                                         'protection_motion': motion_info['elapsed_ms']}, diagnostic), history

    def _stable_geometry(self, prior, predicted, observation, dt):
        ends = np.stack((prior.p0, prior.p1))
        widths = np.array([prior.width0, prior.width1])
        reliable = (observation.get('reason') == 'finite_target_profiles' and
                    observation.get('confidence', 0.) >= self.min_observation_quality and
                    observation.get('support', 0.) >= .45 and
                    observation.get('residual_px', 999.) <= 2.5)
        if reliable:
            shifts = np.asarray(observation['endpoint_normal_offsets_px'])
            measured_widths = np.asarray(observation['observed_widths_px'])
            # Prevent player/crossing fragments from widening a narrow field line
            # without bound. The cap is an explicit tradeoff for broad blur.
            limit = np.maximum(widths * 2.5, widths + 4.)
            reliable = bool(np.all(measured_widths <= limit))
            if reliable:
                ends = ends + shifts[:, None] * prior.normal
                widths = np.maximum(widths, measured_widths)
        detail = dict(observation_used=reliable,
                      observation_confidence=observation.get('confidence', 0.), history_used=False)
        if predicted is not None:
            old_ends = np.stack((predicted.p0, predicted.p1))
            delta = np.max(np.linalg.norm(old_ends - np.stack((prior.p0, prior.p1)), axis=1))
            # Large camera/target disagreement must not drag a stale band across
            # the picture. Ordinary subpixel calibration noise is smoothed.
            if delta <= max(20., prior.width * 4.):
                alpha = 1. - math.exp(-dt / (self.geometry_tau_ms * (1. if reliable else 2.)))
                ends = old_ends + alpha * (ends - old_ends)
                old_widths = np.array([predicted.width0, predicted.width1])
                if reliable:
                    blend = 1. - math.exp(-dt / self.width_tau_ms)
                    widths = np.exp(np.log(old_widths) * (1. - blend) + np.log(widths) * blend)
                else:
                    widths = np.clip(old_widths, .75 * widths, np.maximum(2.5 * widths, widths + 4.))
                detail.update(history_used=True, update_weight=alpha)
            else:
                detail['history_rejected'] = 'large_projection_motion_disagreement'
        reference = np.stack((prior.p0, prior.p1))
        offsets = ends - reference
        distances = np.linalg.norm(offsets, axis=1)
        offsets *= np.minimum(1., self.visible.max_offset_px / np.maximum(1e-9, distances))[:, None]
        ends = reference + offsets
        original_widths = np.array([prior.width0, prior.width1])
        width_cap = np.minimum(64., np.maximum(2.5 * original_widths, original_widths + 4.))
        widths = np.clip(widths, 1., width_cap)
        detail['bounded_to_projection_px'] = self.visible.max_offset_px
        return LineGeometry(*ends, *widths), detail

    def _commit(self, frame, frame_id, timestamp, scene, mode, history, direct_history, small, allowed):
        self._history, self._direct_history = history, direct_history
        self._previous_small, self._previous_allowed = small, allowed
        self._frame_id, self._timestamp_ms = int(frame_id), float(timestamp)
        self._scene_id, self._shape, self._mode = scene, tuple(frame.shape), mode
