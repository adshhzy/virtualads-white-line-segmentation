"""Single-target, motion-compensated line tracking prototype.

Visible masks combine current-frame appearance, a soft geometric prior and
motion-aligned pixel confidence. They are not semantic segmentation or alpha.
Only reliable current measurements authorize visibility; history alone cannot.
Reacquisition is synchronous and bounded in
input size/frequency; its latency is measured, not guaranteed by a timeout.
"""

from dataclasses import dataclass
import math
from time import perf_counter

import cv2
import numpy as np

from .local_evidence import LocalLineObserver
from .pixel_temporal import fuse_confidence
from .motion import MotionEstimate, estimate_background_motion
from experiments.legacy.motion import scene_cut_evidence, validate_homography
from experiments.legacy.observations import (LineGeometry, blend_geometry, clip_geometry, geometry_from_mask,
                           render_band)


@dataclass
class TrackingResult:
    geometry: LineGeometry | None
    geometry_band: np.ndarray
    visible_mask: np.ndarray
    status: str
    confidence: float
    measured: bool
    motion: dict
    timings_ms: dict
    frame_id: int
    timestamp_ms: float
    roi_bbox: tuple
    reason: str = ""
    reset_reason: str = ""
    visibility_status: str = "unknown"
    visible_confidence: np.ndarray | None = None
    search_band: np.ndarray | None = None
    visibility_diagnostics: dict | None = None


class TemporalLineTracker:
    def __init__(self, detector=None, observer=None, max_motion_edge=640,
                 max_gap_ms=250., max_prediction_ms=160.,
                 reacquire_interval_ms=250., min_confidence=.35,
                 max_reacquire_edge=640, association_angle_deg=25.,
                 association_distance_px=8., association_width_ratio=2.,
                 max_search_age_ms=300., reacquire_search_radius_px=12.,
                 visibility_mode="soft", visibility_estimator=None,
                 pixel_history_ms=90., pixel_on_threshold=.58, pixel_off_threshold=.42,
                 pixel_max_weak_ms=100., pixel_pending_confirm_ms=60.,
                 pixel_pending_min_motion_quality=.65, visibility_background_mode="v3"):
        if detector is None:
            from .fixed import FixedDetector
            detector = FixedDetector()
        self.detector = detector
        self.observer = observer if observer is not None else LocalLineObserver()
        if visibility_mode not in ("soft", "legacy", "soft_spatial"):
            raise ValueError("visibility_mode must be soft, legacy or soft_spatial")
        if visibility_background_mode not in ("v3", "robust_weak"):
            raise ValueError("visibility_background_mode must be v3 or robust_weak")
        if (not math.isfinite(pixel_history_ms) or pixel_history_ms <= 0
                or not math.isfinite(pixel_max_weak_ms) or pixel_max_weak_ms <= 0
                or not math.isfinite(pixel_pending_confirm_ms) or pixel_pending_confirm_ms <= 0
                or not 0 < pixel_pending_min_motion_quality <= 1
                or not 0 < pixel_off_threshold <= pixel_on_threshold < 1):
            raise ValueError("Pixel history and hysteresis thresholds are invalid")
        if visibility_estimator is None and visibility_mode != "legacy":
            from .soft_visibility import SoftVisibilityEstimator
            visibility_estimator = SoftVisibilityEstimator(background_mode=visibility_background_mode)
        self.visibility_mode = visibility_mode
        # Selects the built-in spatial estimator only; an injected estimator
        # keeps its own configuration and the legacy visibility path is intact.
        self.visibility_background_mode = visibility_background_mode
        self.visibility_estimator = visibility_estimator
        self.pixel_history_ms = float(pixel_history_ms)
        self.pixel_on_threshold = float(pixel_on_threshold)
        self.pixel_off_threshold = float(pixel_off_threshold)
        self.pixel_max_weak_ms = float(pixel_max_weak_ms)
        self.pixel_pending_confirm_ms = float(pixel_pending_confirm_ms)
        self.pixel_pending_min_motion_quality = float(pixel_pending_min_motion_quality)
        for name, value in (("max_gap_ms", max_gap_ms), ("max_prediction_ms", max_prediction_ms),
                            ("reacquire_interval_ms", reacquire_interval_ms),
                            ("max_search_age_ms", max_search_age_ms),
                            ("reacquire_search_radius_px", reacquire_search_radius_px)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        if not 0 < min_confidence <= 1:
            raise ValueError("min_confidence must be in (0, 1]")
        if max_motion_edge < 32 or max_reacquire_edge < 32:
            raise ValueError("maximum processing edges must be at least 32")
        if not math.isfinite(association_angle_deg) or not 0 < association_angle_deg < 90:
            raise ValueError("association_angle_deg must be finite and in (0, 90)")
        if not math.isfinite(association_distance_px) or association_distance_px <= 0:
            raise ValueError("association_distance_px must be finite and positive")
        if not math.isfinite(association_width_ratio) or association_width_ratio < 1:
            raise ValueError("association_width_ratio must be finite and >= 1")
        self.max_motion_edge = int(max_motion_edge)
        self.max_reacquire_edge = int(max_reacquire_edge)
        self.max_gap_ms = float(max_gap_ms)
        self.max_prediction_ms = float(max_prediction_ms)
        self.reacquire_interval_ms = float(reacquire_interval_ms)
        self.max_search_age_ms = float(max_search_age_ms)
        # Defined in detector-input pixels; refinement runs in original ROI pixels.
        self.reacquire_search_radius_px = float(reacquire_search_radius_px)
        self.min_confidence = float(min_confidence)
        self.association_angle_deg = float(association_angle_deg)
        self.association_distance_px = float(association_distance_px)
        self.association_width_ratio = float(association_width_ratio)
        self.reset()

    def reset(self):
        """Clear the stream, including monotonic frame/time history."""
        self._previous_frame = None
        self._previous_motion_mask = None
        self._frame_id = None
        self._timestamp_ms = None
        self._clear_track()

    def _clear_track(self):
        self._pixel_confidence = None
        self._pixel_mask = None
        self._pixel_weak_age = None
        self._pixel_pending = None
        self._pixel_origin = (0, 0)
        self._geometry = None
        # This is a search hint only. LOST hints never render predicted output.
        self._search_geometry = None
        self._confidence = 0.
        self._last_measured_ms = None
        self._last_reacquire_ms = -math.inf
        self._status = "SEARCH"

    @staticmethod
    def _mask(value, shape, name):
        if value is None:
            return None
        if not isinstance(value, np.ndarray) or value.ndim != 2 or value.shape != shape:
            raise ValueError(name + " must have the frame's HxW shape")
        return (value != 0).astype(np.uint8) * 255

    @staticmethod
    def _roi(roi, shape):
        height, width = shape
        if roi is None:
            return (0, 0, width, height)
        value = np.asarray(roi, dtype=float)
        if value.shape != (4,) or not np.isfinite(value).all() or not np.equal(value, np.round(value)).all():
            raise ValueError("roi_bbox must be four finite integer xyxy coordinates")
        x0, y0, x1, y1 = map(int, value)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("roi_bbox must overlap the frame with positive area")
        return x0, y0, x1, y1

    def _observe(self, image, geometry, roi, occlusion, search_radius):
        x0, y0, x1, y1 = roi
        local = geometry.translated(-x0, -y0)
        mask = None if occlusion is None else occlusion[y0:y1, x0:x1]
        result = self.observer.measure(image[y0:y1, x0:x1], local,
                                       search_radius=search_radius, occlusion_mask=mask)
        if result.geometry is None:
            return None, float(result.confidence), result.reason
        full = clip_geometry(result.geometry.translated(x0, y0), image.shape[:2])
        return full, float(result.confidence), result.reason

    def _reacquire_size(self, roi):
        """Return rounded detector size and its largest inverse pixel scale."""
        width, height = roi[2] - roi[0], roi[3] - roi[1]
        scale = min(1., self.max_reacquire_edge / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        return size, max(width / size[0], height / size[1])

    def _detect(self, image, roi, occlusion):
        x0, y0, x1, y1 = roi
        crop = image[y0:y1, x0:x1]
        height, width = crop.shape[:2]
        size, _ = self._reacquire_size(roi)
        small = cv2.resize(crop, size, interpolation=cv2.INTER_AREA) if size != (width, height) else crop
        mask = self.detector.detect(small)
        if mask.shape != small.shape[:2]:
            raise ValueError("Reacquisition detector returned the wrong mask shape")
        if occlusion is not None:
            excluded = cv2.resize(occlusion[y0:y1, x0:x1], size, interpolation=cv2.INTER_NEAREST)
            mask = np.where(excluded != 0, 0, mask).astype(np.uint8)
        geometry = geometry_from_mask(mask)
        if geometry is None:
            return None
        transform = np.array([[width / size[0], 0, x0], [0, height / size[1], y0], [0, 0, 1.]])
        return clip_geometry(geometry.transformed(transform), image.shape[:2])

    @staticmethod
    def _copy_geometry(geometry):
        if geometry is None:
            return None
        if not isinstance(geometry, LineGeometry):
            raise ValueError("initial_geometry must be a finite LineGeometry")
        # Revalidate even an existing instance: its public arrays are mutable.
        return LineGeometry(geometry.p0, geometry.p1, geometry.width0, geometry.width1)

    def _associated(self, predicted, observed):
        """One current-target gate for both local updates and reacquisition.

        Distance is measured in full-frame pixels at the predicted midpoint;
        widths are compared at corresponding projected endpoints. Initial seeds
        are deliberately not subject to this gate until a target is established.
        """
        if predicted is None or observed is None:
            return False, "missing_prediction_or_observation"
        aligned = observed.aligned_to(predicted)
        cosine = abs(float(aligned.direction @ predicted.direction))
        if cosine < math.cos(math.radians(self.association_angle_deg)):
            return False, "angle"
        distance = abs(float((predicted.midpoint - aligned.p0) @ aligned.normal))
        if distance > self.association_distance_px:
            return False, "distance"
        predicted_points = np.stack((predicted.p0, predicted.p1))
        positions = (aligned.p0 + ((predicted_points - aligned.p0) @ aligned.direction)[:, None]
                     * aligned.direction)
        old_widths = np.array((predicted.width0, predicted.width1))
        new_widths = aligned.widths_at(positions)
        ratios = np.maximum(new_widths / old_widths, old_widths / new_widths)
        if np.max(ratios) > self.association_width_ratio:
            return False, "width_ratio"
        return True, "ok"

    def process(self, frame_bgr, frame_id, timestamp_ms, roi_bbox=None,
                motion_h=None, occlusion_mask=None, force_cut=False,
                motion_mask=None, initial_geometry=None):
        """Process sequentially; failed calls leave tracker state unchanged.

        The snapshot holds references, not frame copies. Internal frame arrays
        and geometries are replaced rather than modified during an update. This
        rollback covers tracker state, not side effects inside caller-supplied
        detector/observer callbacks. Returned geometry is an independent value.
        """
        started = perf_counter()
        initial_geometry = self._copy_geometry(initial_geometry)
        saved_state = {name: value for name, value in self.__dict__.items()
                       if name.startswith("_")}
        try:
            result = self._process(
                frame_bgr, frame_id, timestamp_ms, roi_bbox=roi_bbox,
                motion_h=motion_h, occlusion_mask=occlusion_mask, force_cut=force_cut,
                motion_mask=motion_mask, initial_geometry=initial_geometry)
        except BaseException:
            for name in tuple(self.__dict__):
                if name.startswith("_") and name not in saved_state:
                    delattr(self, name)
            self.__dict__.update(saved_state)
            raise
        result.timings_ms["total"] = (perf_counter() - started) * 1000.
        return result

    def _process(self, frame_bgr, frame_id, timestamp_ms, roi_bbox=None,
                 motion_h=None, occlusion_mask=None, force_cut=False,
                 motion_mask=None, initial_geometry=None):
        started = perf_counter()
        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8 or
                frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or min(frame_bgr.shape[:2]) < 2):
            raise ValueError("frame_bgr must be a nonempty uint8 HxWx3 BGR image")
        if isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, (int, np.integer)):
            raise ValueError("frame_id must be an integer")
        if not math.isfinite(timestamp_ms) or timestamp_ms < 0:
            raise ValueError("timestamp_ms must be finite and nonnegative")
        if self._frame_id is not None and (frame_id <= self._frame_id or timestamp_ms <= self._timestamp_ms):
            raise ValueError("frame_id and timestamp_ms must both strictly increase")
        shape = frame_bgr.shape[:2]
        roi = self._roi(roi_bbox, shape)
        occlusion = self._mask(occlusion_mask, shape, "occlusion_mask")
        allowed = self._mask(motion_mask, shape, "motion_mask")
        if occlusion is not None:
            allowed = np.full(shape, 255, np.uint8) if allowed is None else allowed.copy()
            allowed[occlusion != 0] = 0
        external = None if motion_h is None else validate_homography(motion_h)
        dt = 0. if self._timestamp_ms is None else float(timestamp_ms - self._timestamp_ms)
        timings = {"motion": 0., "observation": 0., "reacquire": 0., "visibility": 0.}
        reset_reason = ""
        if force_cut:
            reset_reason = "forced_cut"
        elif self._previous_frame is not None and self._previous_frame.shape != frame_bgr.shape:
            reset_reason = "shape_changed"
        elif dt > self.max_gap_ms:
            reset_reason = "timestamp_gap"
        if reset_reason:
            self._clear_track()
        motion = MotionEstimate(None, False, "first_frame" if self._previous_frame is None else reset_reason,
                                source="none")
        cut_details = {}
        if self._previous_frame is not None and not reset_reason:
            mark = perf_counter()
            motion = (MotionEstimate(external, True, "caller_supplied", source="external", confidence=1.)
                      if external is not None else estimate_background_motion(
                          self._previous_frame, frame_bgr, self._previous_motion_mask,
                          allowed, max_edge=self.max_motion_edge))
            cut, cut_details = scene_cut_evidence(self._previous_frame, frame_bgr,
                                                   motion.matrix if motion.valid else None)
            if cut:
                reset_reason = "scene_cut_heuristic"
                self._clear_track()
                motion = MotionEstimate(None, False, reset_reason, source="none")
            timings["motion"] = (perf_counter() - mark) * 1000.
        if initial_geometry is not None and self._geometry is not None:
            raise ValueError("initial_geometry is only valid when no target is active")
        if (self._last_measured_ms is None or
                timestamp_ms - self._last_measured_ms > self.max_search_age_ms):
            self._search_geometry = None
        if initial_geometry is not None:
            # An explicit caller seed replaces any undisplayed old search hint.
            self._search_geometry = None
        previous_status = self._status
        predicted = None
        tracked_reference = self._geometry if self._geometry is not None else self._search_geometry
        searching_from_prior = self._geometry is None and tracked_reference is not None
        if tracked_reference is not None:
            try:
                predicted = (tracked_reference.transformed(motion.matrix) if motion.valid
                             else tracked_reference)
                predicted = clip_geometry(predicted, shape)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                motion = MotionEstimate(None, False, "invalid_geometry_projection", source=motion.source)
                # An invalid warp cannot authorize prediction, but current-frame
                # local evidence may still recover near the last known position.
                predicted = clip_geometry(tracked_reference, shape)
            if (self._last_measured_ms is not None and
                    timestamp_ms - self._last_measured_ms <= self.max_search_age_ms):
                self._search_geometry = predicted
        elif initial_geometry is not None:
            predicted = clip_geometry(initial_geometry, shape)
        measured = False
        observed, observed_confidence, reason = None, 0., "no_target"
        if predicted is not None:
            mark = perf_counter()
            search_radius = 12. if motion.valid or tracked_reference is None else 24.
            observed, observed_confidence, reason = self._observe(
                frame_bgr, predicted, roi, occlusion, search_radius)
            measured = observed is not None and observed_confidence >= self.min_confidence
            if measured and tracked_reference is not None:
                measured, association_reason = self._associated(predicted, observed)
                if not measured:
                    reason = "association_rejected:" + association_reason
            if measured and searching_from_prior:
                reason = "recovered_from_search_prior:" + reason
            timings["observation"] += (perf_counter() - mark) * 1000.
        if (not measured and initial_geometry is None and
                timestamp_ms - self._last_reacquire_ms >= self.reacquire_interval_ms):
            mark = perf_counter()
            self._last_reacquire_ms = float(timestamp_ms)
            candidate = self._detect(frame_bgr, roi, occlusion)
            if candidate is not None:
                _, inverse_scale = self._reacquire_size(roi)
                observation, confidence, candidate_reason = self._observe(
                    frame_bgr, candidate, roi, occlusion,
                    self.reacquire_search_radius_px * inverse_scale)
                associated = True
                if tracked_reference is not None:
                    associated, association_reason = self._associated(predicted, observation)
                    if not associated:
                        reason = "reacquisition_association_rejected:" + association_reason
                if observation is not None and confidence >= self.min_confidence and associated:
                    observed, observed_confidence, measured = observation, confidence, True
                    reason = "reacquired:" + candidate_reason
            timings["reacquire"] = (perf_counter() - mark) * 1000.
        if measured:
            observed = clip_geometry(observed, shape)
            if self._geometry is None or predicted is None:
                geometry = observed
            else:
                # Camera motion has already moved the prediction. Only observation
                # residual is filtered; higher quality measurements respond faster.
                tau_ms = 18. + 45. * (1. - np.clip(observed_confidence, 0., 1.))
                alpha = float(np.clip(1. - math.exp(-dt / tau_ms), .15, 1.))
                if not motion.valid:
                    alpha = max(alpha, .85)
                geometry = blend_geometry(predicted, observed, alpha)
            self._geometry = clip_geometry(geometry, shape)
            self._search_geometry = self._geometry
            self._confidence = float(np.clip(observed_confidence, 0., 1.))
            self._last_measured_ms = float(timestamp_ms)
            self._status = "TRACKING"
        elif (self._geometry is not None and predicted is not None and motion.valid and
              timestamp_ms - self._last_measured_ms <= self.max_prediction_ms):
            self._geometry = predicted
            self._confidence *= math.exp(-dt / self.max_prediction_ms)
            self._status = "DEGRADED"
            reason = "predicted_without_current_measurement:" + reason
        else:
            had_target = self._geometry is not None or previous_status in ("TRACKING", "DEGRADED", "LOST")
            self._geometry = None
            self._confidence = 0.
            self._status = "LOST" if had_target else "SEARCH"
            if predicted is not None and not motion.valid and self._last_measured_ms is not None:
                reason = "no_reliable_motion_or_measurement"
        geometry_band = np.zeros(shape, np.uint8)
        visible = np.zeros(shape, np.uint8)
        pixel_confidence = np.zeros(shape, np.float32)
        search_band = np.zeros(shape, np.uint8)
        visibility_diagnostics = {"mode": self.visibility_mode, "history_used": False,
                                  "confidence_is_probability": False}
        next_pixel_confidence, next_pixel_mask, next_pixel_origin = None, None, (0, 0)
        next_pixel_weak_age = None
        next_pixel_pending = None
        if self._geometry is not None:
            mark = perf_counter()
            geometry_band = render_band(shape, self._geometry)
            if measured:
                x0, y0, x1, y1 = roi
                local_occlusion = None if occlusion is None else occlusion[y0:y1, x0:x1]
                local_geometry = self._geometry.translated(-x0, -y0)
                if self.visibility_mode == "legacy":
                    current_visible = self.observer.visible_mask(
                        frame_bgr[y0:y1, x0:x1], local_geometry,
                        occlusion_mask=local_occlusion)
                    visible[y0:y1, x0:x1] = current_visible
                    visible[geometry_band == 0] = 0
                    search_band[y0:y1, x0:x1] = geometry_band[y0:y1, x0:x1]
                    pixel_confidence[:] = visible / 255.
                else:
                    # A bounded uncertainty margin widens search, never narrows it
                    # to the fitted width. Geometry remains a soft appearance prior.
                    residual = 0. if motion.residual_px is None else motion.residual_px
                    uncertainty = min(4., 2. * (1. - self._confidence) + max(0., residual))
                    sx0, sy0, sx1, sy1 = 0, 0, x1 - x0, y1 - y0
                    if hasattr(self.visibility_estimator, "processing_bounds"):
                        sx0, sy0, sx1, sy1 = self.visibility_estimator.processing_bounds(
                            (y1 - y0, x1 - x0), local_geometry, uncertainty_px=uncertainty)
                    vx0, vy0, vx1, vy1 = x0 + sx0, y0 + sy0, x0 + sx1, y0 + sy1
                    pixel_occlusion = None if occlusion is None else occlusion[vy0:vy1, vx0:vx1]
                    evidence = self.visibility_estimator.compute(
                        frame_bgr[vy0:vy1, vx0:vx1], local_geometry.translated(-sx0, -sy0),
                        occlusion_mask=pixel_occlusion, uncertainty_px=uncertainty)
                    use_history = (self.visibility_mode == "soft" and motion.valid
                                   and not reset_reason)
                    quality = (1. if motion.source == "external" else motion.confidence)
                    local_confidence, current_visible, fusion_details, weak_age, pending = fuse_confidence(
                        evidence, previous_confidence=self._pixel_confidence,
                        previous_mask=self._pixel_mask, previous_weak_age=self._pixel_weak_age,
                        previous_pending=self._pixel_pending, return_pending=True,
                        motion_h=motion.matrix if use_history else None,
                        roi_origin=(vx0, vy0), previous_origin=self._pixel_origin,
                        dt_ms=dt, history_ms=self.pixel_history_ms,
                        on_threshold=self.pixel_on_threshold, off_threshold=self.pixel_off_threshold,
                        motion_quality=quality, max_weak_ms=self.pixel_max_weak_ms,
                        pending_confirm_ms=self.pixel_pending_confirm_ms,
                        pending_min_motion_quality=self.pixel_pending_min_motion_quality)
                    pixel_confidence[vy0:vy1, vx0:vx1] = local_confidence
                    visible[vy0:vy1, vx0:vx1] = current_visible
                    search_band[vy0:vy1, vx0:vx1] = evidence.search_mask
                    visibility_diagnostics.update(evidence.diagnostics)
                    visibility_diagnostics.update(fusion_details)
                    visibility_diagnostics['processing_bbox_full_frame'] = [vx0, vy0, vx1, vy1]
                    if pixel_occlusion is not None:
                        local_confidence[pixel_occlusion != 0] = 0
                        current_visible[pixel_occlusion != 0] = 0
                        weak_age[pixel_occlusion != 0] = 0
                        if pending is not None:
                            pending.age_ms[pixel_occlusion != 0] = 0
                            pending.observations[pixel_occlusion != 0] = 0
                            if pending.lapse_ms is not None:
                                pending.lapse_ms[pixel_occlusion != 0] = 0
                    if self.visibility_mode == "soft":
                        # Local fusion arrays are fresh and only copied into the
                        # public full-frame result, so private history needs no
                        # second full-frame copy and cannot alias returned data.
                        next_pixel_confidence, next_pixel_mask = local_confidence, current_visible
                        next_pixel_origin = (vx0, vy0)
                        next_pixel_weak_age = weak_age
                        next_pixel_pending = pending
                if occlusion is not None:
                    visible[occlusion != 0] = 0
                    pixel_confidence[occlusion != 0] = 0
            timings["visibility"] = (perf_counter() - mark) * 1000.
        # No current observation means unknown visibility, never a history hold.
        self._pixel_confidence, self._pixel_mask = next_pixel_confidence, next_pixel_mask
        self._pixel_origin = next_pixel_origin
        self._pixel_weak_age = next_pixel_weak_age
        self._pixel_pending = next_pixel_pending
        self._previous_frame = frame_bgr.copy()
        self._previous_motion_mask = None if allowed is None else allowed.copy()
        self._frame_id = int(frame_id)
        self._timestamp_ms = float(timestamp_ms)
        motion_info = motion.to_dict()
        motion_info["cut_evidence"] = cut_details
        motion_info["quality_is_probability"] = False
        timings["total"] = (perf_counter() - started) * 1000.
        return TrackingResult(self._copy_geometry(self._geometry), geometry_band, visible, self._status,
                              self._confidence, measured, motion_info, timings,
                              int(frame_id), float(timestamp_ms), roi, reason, reset_reason,
                              visibility_status="appearance_supported" if measured else "unknown",
                              visible_confidence=pixel_confidence, search_band=search_band,
                              visibility_diagnostics=visibility_diagnostics)
