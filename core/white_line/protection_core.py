"""Finite protection geometry, result contracts and optional background motion.

This module imports no visible-pixel pipeline, archived baseline or legacy
detector. The checkout-only protection module re-exports these same objects.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import cv2
import numpy as np

from .motion import estimate_background_motion
from .observations import LineGeometry
from .projected_regions import REGION_IDS, ProjectedRegion, _pixel_bbox, _visible_band_segment
from .result_types import CalibratedFrameResult, CalibratedRegionResult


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
    if pad.shape != (2,) or not all(math.isfinite(x) and x >= 0 for x in pad):
        raise ValueError('padding must contain two finite nonnegative values')
    pad_x, pad_y = pad.tolist()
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
                not all(math.isfinite(v) for v in points.flat) or
                not (0 < widths[0] <= 64 and 0 < widths[1] <= 64) or
                not math.isfinite(uncertainty) or uncertainty < 0):
            raise ValueError('Direct endpoints/widths/uncertainty must be finite and valid')
        delta = points[1] - points[0]
        length = math.sqrt(delta.dot(delta))
        if length < 1e-6:
            raise ValueError('LineGeometry requires finite distinct points and positive widths')
        dx, dy = delta.tolist()
        normal = (-dy / length, dx / length)
        visible = _visible_band_segment(points, widths, normal, width, height)
        diagnostics = dict(source='direct_image_prior', uncertainty_px=uncertainty,
                           projected_length_px=length)
        bbox = None
        if visible is not None:
            radius = .5 * max(widths.tolist())
            x0, y0, x1, y1 = _pixel_bbox(visible, width, height,
                radius * abs(normal[0]) + pad_x, radius * abs(normal[1]) + pad_y)
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                bbox = x0, y0, x1, y1
        regions.append(ProjectedRegion(region_id, bbox, points.copy(), widths.copy(),
            'ok' if bbox is not None else 'out_of_frame', diagnostics))
    return regions



class ProtectionMotion:
    """The existing motion-only state used by the full-line processor.

    State is committed by the caller only after successful processing. No
    visible-mask estimator or compatibility detector is constructed here.
    """
    def __init__(self, *, estimate_motion=True, motion_max_edge=480, temporal=True):
        if not isinstance(motion_max_edge, int) or motion_max_edge < 32:
            raise ValueError('motion_max_edge must be an integer >= 32')
        self.estimate_motion, self.motion_max_edge = bool(estimate_motion), motion_max_edge
        self.temporal = bool(temporal)
        self.reset()

    def reset(self):
        self._previous_small = self._previous_allowed = None

    def _motion(self, frame, occlusion, reset, supplied, fallback, *, flow_estimator=None):
        if flow_estimator is None:
            flow_estimator = estimate_background_motion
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
                estimate = flow_estimator(self._previous_small, small,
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
