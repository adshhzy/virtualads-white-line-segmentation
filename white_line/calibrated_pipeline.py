"""Three finite pitch targets driven by supplied calibration, with local masks.

This adapter replaces the upstream camera estimator with its recorded output.
It never redetects a target using LSD, copies a complete frame into each tracker,
or turns a projected band into visible paint. Geometry and motion are priors;
every output pixel still needs current appearance evidence. Distortion must be
handled upstream: a ground-plane homography describes pinhole/rectified images.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import cv2
import numpy as np

from .observations import LineGeometry
from .pixel_temporal import PendingEvidence, fuse_confidence
from .projected_regions import (camera_plane_homography, project_regions,
                                target_extent_mask, world_to_image_from_camera)
from .soft_visibility import PixelEvidence, SoftVisibilityEstimator


@dataclass
class CalibratedRegionResult:
    region_id: str
    bbox: tuple | None
    status: str
    projected_endpoints: np.ndarray | None
    geometry: LineGeometry | None
    geometry_band: np.ndarray | None
    visible_mask: np.ndarray | None
    visible_confidence: np.ndarray | None
    search_band: np.ndarray | None
    target_extent: np.ndarray | None
    diagnostics: dict
    timings_ms: dict


@dataclass
class CalibratedFrameResult:
    frame_id: int
    timestamp_ms: float
    scene_id: str
    frame_shape: tuple
    regions: list[CalibratedRegionResult]
    timings_ms: dict
    diagnostics: dict

    def compose_full_frame_mask(self, shape=None):
        """Allocate one optional full-frame union; ROI masks remain independent."""
        shape = self.frame_shape[:2] if shape is None else tuple(shape[:2])
        if tuple(shape) != tuple(self.frame_shape[:2]):
            raise ValueError('Composition shape must match the original frame')
        mask = np.zeros(shape, np.uint8)
        for region in self.regions:
            if region.bbox is None or region.visible_mask is None:
                continue
            x0, y0, x1, y1 = region.bbox
            np.maximum(mask[y0:y1, x0:x1], region.visible_mask,
                       out=mask[y0:y1, x0:x1])
        return mask


@dataclass
class _RegionHistory:
    geometry: LineGeometry
    origin: tuple
    confidence: np.ndarray
    visible: np.ndarray
    weak_age: np.ndarray
    pending: PendingEvidence | None


def _copy_geometry(geometry):
    return LineGeometry(geometry.p0, geometry.p1, geometry.width0, geometry.width1)


def _finite_band(shape, geometry, extent):
    """Diagnostic geometric band, deliberately distinct from visible pixels."""
    ys, xs = np.indices(shape, dtype=np.float32)
    dx, dy = xs - geometry.p0[0], ys - geometry.p0[1]
    along = dx * geometry.direction[0] + dy * geometry.direction[1]
    distance = np.abs(dx * geometry.normal[0] + dy * geometry.normal[1])
    width = np.clip(geometry.width0 + along / geometry.length
                    * (geometry.width1 - geometry.width0), .5, 64.)
    return ((distance <= width * .5) & (extent != 0)).astype(np.uint8) * 255


def _refine_finite_line(image, prior, *, occlusion=None, max_offset=8., samples=48):
    """Fit small normal residuals on the finite target, without extending it.

    Background and paint samples are local. Crossings/players may still confuse
    this appearance model unless the caller supplies an occlusion mask. A failed
    global fit does not suppress otherwise valid per-pixel evidence from the
    supplied calibration. The fit only refines geometry, never fills paint.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    # Sample only the portion of the business segment intersecting the ROI.
    start, delta = prior.p0, prior.p1 - prior.p0
    lower, upper = 0., 1.
    for axis, maximum in ((0, width - 1), (1, height - 1)):
        if abs(delta[axis]) < 1e-12:
            if not 0 <= start[axis] <= maximum:
                return None, dict(reason='outside_target', support=0., confidence=0.)
        else:
            ends = sorted((-start[axis] / delta[axis], (maximum - start[axis]) / delta[axis]))
            lower, upper = max(lower, ends[0]), min(upper, ends[1])
    if upper <= lower:
        return None, dict(reason='outside_target', support=0., confidence=0.)
    visible_fraction = upper - lower
    fractions = np.linspace(lower + .02 * visible_fraction, upper - .02 * visible_fraction, samples)
    centers = prior.p0 + fractions[:, None] * (prior.p1 - prior.p0)
    inside = ((centers[:, 0] >= 0) & (centers[:, 0] <= width - 1)
              & (centers[:, 1] >= 0) & (centers[:, 1] <= height - 1))
    fractions, centers = fractions[inside], centers[inside]
    if len(centers) < 5:
        return None, dict(reason='insufficient_target_samples', support=0., confidence=0.)
    radius = min(64., max(12., max_offset + max(prior.width0, prior.width1) + 6.))
    offsets = np.arange(-radius, radius + .25, .5, dtype=np.float32)
    points = centers[:, None, :] + offsets[None, :, None] * prior.normal
    mx, my = points[..., 0].astype(np.float32), points[..., 1].astype(np.float32)
    valid = ((mx >= 0) & (mx <= width - 1) & (my >= 0) & (my <= height - 1))
    profiles = cv2.remap(gray, mx, my, cv2.INTER_LINEAR).astype(np.float32)
    if occlusion is not None:
        # Linear support excludes the whole interpolation footprint of a mask.
        blocked = cv2.remap((occlusion != 0).astype(np.float32), mx, my,
                            cv2.INTER_LINEAR) > 0
        valid &= ~blocked
    records = []
    for index, profile in enumerate(profiles):
        expected = float(np.clip(prior.widths_at(centers[index]), 1., 64.))
        sides = valid[index] & (np.abs(offsets) > max_offset + expected * .5 + 1.)
        background_values = profile[sides]
        if len(background_values) < 6:
            continue
        background = float(np.median(background_values))
        noise = max(2., float(np.median(np.abs(background_values - background))))
        center_values = profile[valid[index] & (np.abs(offsets) < max_offset + expected)]
        if len(center_values) < 3:
            continue
        peak = float(np.median(np.partition(center_values, -3)[-3:]))
        if peak - background < 7.:
            continue
        threshold = background + max(4.2, .48 * (peak - background))
        on = (profile > threshold) & valid[index]
        transitions = np.diff(np.r_[False, on, False].astype(np.int8))
        choices = []
        for start, stop in zip(np.flatnonzero(transitions == 1),
                               np.flatnonzero(transitions == -1)):
            if start == 0 or stop == len(offsets) or stop - start < 2:
                continue
            if not valid[index, start - 1] or not valid[index, stop]:
                continue
            left = offsets[start - 1] + .5 * np.clip(
                (threshold - profile[start - 1]) / max(1e-5, profile[start] - profile[start - 1]), 0, 1)
            right = offsets[stop - 1] + .5 * np.clip(
                (profile[stop - 1] - threshold) / max(1e-5, profile[stop - 1] - profile[stop]), 0, 1)
            observed_width, shift = float(right - left), float((right + left) * .5)
            contrast = float(np.median(profile[start:stop]) - background)
            if (abs(shift) > max_offset or not .75 <= observed_width <= min(64., 6 * expected + 2.)
                    or contrast < 7.):
                continue
            quality = contrast / (contrast + 2 * noise + 5.)
            score = quality - .4 * abs(shift) / max_offset - .1 * abs(math.log(observed_width / expected))
            choices.append((score, shift, observed_width, quality))
        if choices:
            _, shift, observed_width, quality = max(choices)
            records.append((fractions[index], shift, observed_width, quality))
    if len(records) < max(5, int(.2 * len(centers))):
        return None, dict(reason='weak_local_geometry', support=len(records) / len(centers), confidence=0.)
    values = np.asarray(records)
    matrix = np.c_[np.ones(len(values)), values[:, 0] - .5]
    weight = values[:, 3].copy()
    for _ in range(3):
        root = np.sqrt(weight)
        fit = np.linalg.lstsq(matrix * root[:, None], values[:, 1] * root, rcond=None)[0]
        residual = values[:, 1] - matrix @ fit
        scale = max(.5, float(1.4826 * np.median(np.abs(residual - np.median(residual)))))
        weight = values[:, 3] * np.minimum(1., 1.5 * scale / np.maximum(.01, np.abs(residual)))
    inliers = np.abs(residual) < max(1.5, 2.5 * scale)
    coverage = float(np.count_nonzero(inliers) / len(centers))
    if np.count_nonzero(inliers) < 5 or np.ptp(values[inliers, 0]) < .15 * visible_fraction:
        return None, dict(reason='insufficient_geometry_coverage', support=coverage, confidence=0.)
    ends = np.array([[1., -.5], [1., .5]])
    shifts = np.clip(ends @ fit, -max_offset, max_offset)
    width_fit = np.linalg.lstsq(matrix[inliers], values[inliers, 2], rcond=None)[0]
    widths = np.clip(ends @ width_fit, 1., 64.)
    if visible_fraction < .25:
        # A short visible portion constrains translation/scale, not a reliable
        # angle/width slope across the unseen remainder of the business segment.
        shifts[:] = np.clip(np.median(values[inliers, 1]), -max_offset, max_offset)
        expected_widths = prior.width0 + values[inliers, 0] * (prior.width1 - prior.width0)
        ratio = float(np.median(values[inliers, 2] / np.maximum(1., expected_widths)))
        widths = np.clip(np.array([prior.width0, prior.width1]) * ratio, 1., 64.)
    endpoints = np.stack((prior.p0, prior.p1)) + shifts[:, None] * prior.normal
    observed = LineGeometry(*endpoints, *widths)
    rms = float(np.sqrt(np.mean(residual[inliers] ** 2)))
    quality = float(np.clip(coverage * np.mean(values[inliers, 3]) * np.exp(-rms / 3.), 0, 1))
    return observed, dict(reason='finite_target_profiles', support=coverage, confidence=quality,
                          residual_px=rms, endpoint_normal_offsets_px=shifts.tolist(),
                          observed_widths_px=widths.tolist())


class CalibratedWhiteLineSegmenter:
    """Reusable three-target processor; calibration is required on every frame.

    ``world_to_image`` maps centered pitch metres to full-frame image pixels.
    Alternatively supply K and world-to-camera w2c. ``segments_world`` can map
    a dataset's pitch template exactly; all three semantic IDs remain fixed.
    Different scene_id/force_cut, long gaps, shape or template changes reset
    history. A cropped image without its full-frame calibration is invalid usage.
    """
    def __init__(self, *, background_mode='v3', padding=(50, 70),
                 physical_line_width=.12, end_margin_px=2., max_offset_px=16.,
                 uncertainty_px=2., refine_geometry=True, temporal=True,
                 max_gap_ms=250., min_motion_quality=.65, estimator=None):
        for name, value in (('physical_line_width', physical_line_width),
                            ('max_offset_px', max_offset_px), ('max_gap_ms', max_gap_ms)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be finite and positive')
        if (not math.isfinite(end_margin_px) or end_margin_px < 0
                or not math.isfinite(uncertainty_px) or uncertainty_px < 0
                or not math.isfinite(min_motion_quality) or not 0 < min_motion_quality <= 1):
            raise ValueError('Invalid extent, uncertainty or motion quality')
        self.padding = tuple(padding)
        self.physical_line_width = float(physical_line_width)
        self.end_margin_px = float(end_margin_px)
        self.max_offset_px = float(max_offset_px)
        self.uncertainty_px = float(uncertainty_px)
        self.refine_geometry = bool(refine_geometry)
        self.temporal = bool(temporal)
        self.max_gap_ms = float(max_gap_ms)
        self.min_motion_quality = float(min_motion_quality)
        self.estimator = estimator if estimator is not None else SoftVisibilityEstimator(background_mode=background_mode)
        self.reset()

    def reset(self):
        self._history = {}
        self._previous_h = None
        self._frame_id = self._timestamp_ms = self._shape = self._scene_id = None
        self._segments = None
        self._calibration_confidence = None

    def process(self, frame_bgr, frame_id, timestamp_ms, *, world_to_image=None,
                K=None, w2c=None, scene_id='default', occlusion_mask=None,
                force_cut=False, calibration_confidence=1., segments_world=None):
        started = perf_counter()
        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8
                or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3
                or min(frame_bgr.shape[:2]) < 2):
            raise ValueError('frame_bgr must be uint8 HxWx3 BGR with H/W >= 2')
        if isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, (int, np.integer)):
            raise ValueError('frame_id must be an integer')
        if not math.isfinite(timestamp_ms) or timestamp_ms < 0:
            raise ValueError('timestamp_ms must be finite and nonnegative')
        if not isinstance(scene_id, str) or not scene_id:
            raise ValueError('scene_id must be a nonempty string')
        if not math.isfinite(calibration_confidence) or not 0 <= calibration_confidence <= 1:
            raise ValueError('calibration_confidence must be in [0,1]')
        if (world_to_image is None) == (K is None and w2c is None):
            raise ValueError('Supply exactly world_to_image or both K and w2c')
        if world_to_image is None and (K is None or w2c is None):
            raise ValueError('Both K and w2c are required')
        shape = frame_bgr.shape[:2]
        if occlusion_mask is not None:
            if not isinstance(occlusion_mask, np.ndarray) or occlusion_mask.shape != shape:
                raise ValueError('occlusion_mask must have full-frame HxW shape')
            if not np.isfinite(occlusion_mask).all():
                raise ValueError('occlusion_mask must be finite')
        from .integration import DEFAULT_FIELD_SEGMENTS
        segments = np.asarray(DEFAULT_FIELD_SEGMENTS if segments_world is None else segments_world,
                              dtype=np.float64).copy()
        # Project/validate before committing any state. Work below only reads old
        # history; an exception cannot consume a frame or damage an earlier mask.
        mark = perf_counter()
        if world_to_image is None:
            from .projected_regions import project_regions_from_camera
            h = world_to_image_from_camera(K, w2c)
            projected = project_regions_from_camera(shape, K, w2c, padding=self.padding,
                physical_line_width=self.physical_line_width, segments=segments)
        else:
            h = np.asarray(world_to_image, dtype=np.float64).copy()
            projected = project_regions(shape, h, padding=self.padding,
                physical_line_width=self.physical_line_width, segments=segments)
        projection_ms = (perf_counter() - mark) * 1000.
        reset_reason = ''
        if self._frame_id is None:
            reset_reason = 'first_frame'
        elif force_cut:
            reset_reason = 'forced_cut'
        elif scene_id != self._scene_id:
            reset_reason = 'scene_changed'
        elif tuple(shape) != self._shape:
            reset_reason = 'shape_changed'
        elif not np.array_equal(segments, self._segments, equal_nan=True):
            reset_reason = 'pitch_template_changed'
        if not reset_reason and (frame_id <= self._frame_id or timestamp_ms <= self._timestamp_ms):
            raise ValueError('Frame ID and timestamp must increase within a scene')
        dt = 0. if reset_reason else float(timestamp_ms - self._timestamp_ms)
        if not reset_reason and dt > self.max_gap_ms:
            reset_reason = 'timestamp_gap'
        motion = None
        history = {} if reset_reason else self._history
        mark = perf_counter()
        motion_quality = min(calibration_confidence, self._calibration_confidence or 0.)
        if (not reset_reason and self.temporal
                and motion_quality >= self.min_motion_quality):
            motion = camera_plane_homography(self._previous_h, h)
        motion_ms = (perf_counter() - mark) * 1000.
        results, next_history = [], {}
        totals = dict(projection=projection_ms, camera_motion=motion_ms,
                      refinement=0., spatial=0., fusion=0., region_outputs=0.)
        for region in projected:
            region_start = perf_counter()
            timings = dict(refinement=0., spatial=0., fusion=0., outputs=0.)
            if region.bbox is None or region.status != 'ok':
                results.append(CalibratedRegionResult(region.region_id, None, region.status,
                    None if region.endpoints is None else region.endpoints.copy(),
                    None, None, None, None, None, None, dict(region.diagnostics), timings))
                continue
            x0, y0, x1, y1 = region.bbox
            roi = frame_bgr[y0:y1, x0:x1]
            if min(roi.shape[:2]) < 2:
                results.append(CalibratedRegionResult(region.region_id, None, 'invalid_projection',
                    region.endpoints.copy(), None, None, None, None, None, None,
                    {**region.diagnostics, 'reason': 'subpixel_roi'}, timings))
                continue
            origin = np.array([x0, y0])
            widths = np.clip(region.widths, 1., 64.)
            prior = LineGeometry(*(region.endpoints - origin), *widths)
            blocked = None if occlusion_mask is None else occlusion_mask[y0:y1, x0:x1]
            old = history.get(region.region_id)
            predicted = None
            if old is not None and motion is not None:
                try:
                    predicted = old.geometry.transformed(motion).translated(-x0, -y0)
                except (ValueError, FloatingPointError):
                    old = None
            mark = perf_counter()
            observed, observation = (None, dict(reason='refinement_disabled', support=0., confidence=0.))
            if self.refine_geometry and calibration_confidence > 0:
                observed, observation = _refine_finite_line(roi, prior, occlusion=blocked,
                                                           max_offset=self.max_offset_px)
            geometry = self._blend_residual(prior, observed, predicted, dt, observation)
            timings['refinement'] = (perf_counter() - mark) * 1000.
            mark = perf_counter()
            extent = target_extent_mask(region, end_margin_px=self.end_margin_px)
            evidence = self.estimator.compute(roi, geometry, occlusion_mask=blocked,
                uncertainty_px=self.uncertainty_px + 4. * (1. - calibration_confidence))
            # The semantic segment extent is independent of observed width and
            # of context crop padding. It must constrain pending/history too.
            allowed = extent != 0
            if blocked is not None:
                allowed &= blocked == 0
            if calibration_confidence == 0:
                allowed[:] = False
            current = PixelEvidence(np.where(allowed, evidence.confidence, 0).astype(np.float32),
                np.where(allowed, evidence.search_mask, 0).astype(np.uint8),
                evidence.eligible & allowed, dict(evidence.diagnostics),
                None if evidence.structural_support is None else
                np.where(allowed, evidence.structural_support, 0).astype(np.float32))
            timings['spatial'] = (perf_counter() - mark) * 1000.
            mark = perf_counter()
            confidence, visible, fusion, weak_age, pending = fuse_confidence(current,
                previous_confidence=None if old is None else old.confidence,
                previous_mask=None if old is None else old.visible,
                previous_weak_age=None if old is None else old.weak_age,
                previous_pending=None if old is None else old.pending,
                roi_origin=(x0, y0), previous_origin=(0, 0) if old is None else old.origin,
                motion_h=motion, dt_ms=dt, motion_quality=motion_quality, return_pending=True)
            timings['fusion'] = (perf_counter() - mark) * 1000.
            mark = perf_counter()
            if not self.temporal:
                # fuse_confidence with no H is the identical cold spatial gate.
                fusion['history_used'] = False
            global_geometry = geometry.translated(x0, y0)
            if self.temporal and calibration_confidence > 0:
                next_history[region.region_id] = _RegionHistory(_copy_geometry(global_geometry),
                    (x0, y0), confidence, visible, weak_age, pending)
            count = int(cv2.countNonZero(visible))
            status = 'visible' if count else 'no_current_evidence'
            if calibration_confidence == 0:
                status = 'calibration_untrusted'
            elif blocked is not None and np.any(extent) and np.all(blocked[extent != 0] != 0):
                status = 'occluded'
            diagnostics = {**region.diagnostics, 'observation': observation,
                'spatial': current.diagnostics, 'temporal': fusion,
                'visible_pixels': count, 'roi_pixels': int(roi.shape[0] * roi.shape[1]),
                'calibration_confidence': float(calibration_confidence),
                'geometry_source': 'calibration_with_bounded_image_residual',
                'requires_global_line_measurement': False,
                'calibration_quality_is_probability': False}
            results.append(CalibratedRegionResult(region.region_id, region.bbox, status,
                region.endpoints.copy(), global_geometry, _finite_band(roi.shape[:2], geometry, extent),
                visible.copy(), confidence.copy(), current.search_mask.copy(), extent,
                diagnostics, timings))
            timings['outputs'] = (perf_counter() - mark) * 1000.
            timings['total'] = (perf_counter() - region_start) * 1000.
            for key in ('refinement', 'spatial', 'fusion'):
                totals[key] += timings[key]
            totals['region_outputs'] += timings['outputs']
        # Atomic update and independent ownership of state. No full-frame copy.
        self._history = next_history
        self._previous_h = h.copy()
        self._frame_id, self._timestamp_ms = int(frame_id), float(timestamp_ms)
        self._shape, self._scene_id, self._segments = tuple(shape), scene_id, segments.copy()
        self._calibration_confidence = float(calibration_confidence)
        totals['total'] = (perf_counter() - started) * 1000.
        return CalibratedFrameResult(int(frame_id), float(timestamp_ms), scene_id,
            tuple(frame_bgr.shape), results, totals,
            dict(reset_reason=reset_reason, motion_source='supplied_ground_plane_calibration',
                 motion_h=None if motion is None else motion.tolist(),
                 motion_quality=float(motion_quality), full_frame_history_copies=0,
                 active_rois=sum(item.bbox is not None for item in results),
                 processed_roi_pixels=sum(item.diagnostics.get('roi_pixels', 0) for item in results),
                 upstream_calibration_time_included=False,
                 composition_and_io_time_included=False))

    def _blend_residual(self, prior, observed, predicted, dt, observation):
        reference = np.stack((prior.p0, prior.p1))
        prior_widths = np.array([prior.width0, prior.width1])
        def residual(geometry):
            shift = (np.stack((geometry.p0, geometry.p1)) - reference) @ prior.normal
            return np.clip(shift, -self.max_offset_px, self.max_offset_px), np.array([geometry.width0, geometry.width1])
        if observed is not None and observation['confidence'] >= .1:
            shifts, widths = residual(observed)
            if predicted is not None:
                old_shift, old_width = residual(predicted)
                alpha = float(np.clip(1. - math.exp(-dt / (40. + 80. * (1. - observation['confidence']))), .15, 1.))
                shifts = old_shift + alpha * (shifts - old_shift)
                widths = old_width + alpha * (widths - old_width)
        elif predicted is not None:
            shifts, widths = residual(predicted)
            decay = math.exp(-dt / 120.)
            shifts *= decay
            widths = prior_widths + decay * (widths - prior_widths)
        else:
            return _copy_geometry(prior)
        ends = reference + shifts[:, None] * prior.normal
        return LineGeometry(*ends, *np.clip(widths, 1., 64.))
