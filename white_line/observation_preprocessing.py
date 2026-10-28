"""Per-call shared image preparation and geometric observation uncertainty.

Prepared frames are snapshots for one processing call, not cross-frame caches.
The covariance is a conservative block-based diagnostic, not a calibrated
probability or a promise that a systematically wrong line will be detected.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import cv2
import numpy as np


def validate_observation_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 2):
        raise ValueError('frame_bgr must be nonempty uint8 HxWx3 BGR')


@dataclass(frozen=True, init=False)
class PreparedObservationFrame:
    """Owned read-only gray/blocked arrays; source identity guards wrong frames."""
    source_frame: np.ndarray = field(repr=False)
    gray: np.ndarray = field(repr=False)
    blocked: np.ndarray | None = field(repr=False)
    frame_shape: tuple
    preparation_ms: float

    def __init__(self):
        raise TypeError('Use prepare_observation_frame to create a validated frame context')


def prepare_observation_frame(frame_bgr, *, occlusion_mask=None, gray_image=None):
    started = perf_counter()
    validate_observation_frame(frame_bgr)
    shape = frame_bgr.shape[:2]
    if gray_image is not None and (not isinstance(gray_image, np.ndarray)
            or gray_image.dtype != np.uint8 or gray_image.shape != shape):
        raise ValueError('gray_image must be uint8 with the full frame HxW shape')
    if occlusion_mask is not None and (not isinstance(occlusion_mask, np.ndarray)
            or occlusion_mask.shape != shape or occlusion_mask.dtype.kind not in 'buif'
            or (occlusion_mask.dtype.kind == 'f' and not np.isfinite(occlusion_mask).all())):
        raise ValueError('occlusion_mask must be finite real full-frame HxW')
    gray = (cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if gray_image is None
            else np.array(gray_image, dtype=np.uint8, order='C', copy=True))
    blocked = None if occlusion_mask is None else (occlusion_mask != 0).astype(np.float32)
    gray.setflags(write=False)
    if blocked is not None:
        blocked.setflags(write=False)
    result = object.__new__(PreparedObservationFrame)
    for key, value in dict(source_frame=frame_bgr, gray=gray, blocked=blocked,
            frame_shape=tuple(frame_bgr.shape), preparation_ms=(perf_counter()-started)*1000.).items():
        object.__setattr__(result, key, value)
    return result


def resolve_observation_frame(frame_bgr, prepared, *, occlusion_mask=None, gray_image=None):
    validate_observation_frame(frame_bgr)
    if prepared is None:
        return prepare_observation_frame(frame_bgr, occlusion_mask=occlusion_mask, gray_image=gray_image)
    if occlusion_mask is not None or gray_image is not None:
        raise ValueError('prepared cannot be combined with raw occlusion_mask or gray_image')
    if (not isinstance(prepared, PreparedObservationFrame)
            or prepared.source_frame is not frame_bgr or prepared.frame_shape != tuple(frame_bgr.shape)):
        raise ValueError('prepared must belong to this exact frame and shape')
    return prepared


def line_observation_uncertainty(prior, geometry, samples, weights, block_ids, visible):
    """Approximate prior-normal offset covariance at the two visible anchors.

    The weighted design uses all accepted sample locations, but its effective
    observation count is based on block totals. Duplicating dense points within
    one block therefore cannot manufacture independent geometric certainty.
    """
    unavailable = dict(available=False, calibrated=False, reason='insufficient_geometric_support')
    keep = np.asarray(weights) > 0
    if geometry is None or np.count_nonzero(keep) < 2:
        return unavailable
    points, weight = np.asarray(samples)[keep], np.asarray(weights)[keep]
    blocks = np.asarray(block_ids)[keep]
    anchors = np.asarray(visible, np.float64)
    along_anchors = (anchors - prior.p0) @ prior.direction
    length = float(along_anchors[1] - along_anchors[0])
    if length <= 1e-6:
        return unavailable
    along = (points - prior.p0) @ prior.direction
    x = (along - float(np.mean(along_anchors))) / length
    design = np.column_stack((np.ones(len(x)), x))
    normalized = weight / weight.sum()
    information = design.T @ (normalized[:, None] * design)
    if np.linalg.det(information) <= 1e-12:
        return unavailable
    totals = np.array([weight[blocks == key].sum() for key in np.unique(blocks)])
    effective_blocks = float(totals.sum() ** 2 / (totals @ totals))
    residuals = (points - geometry.p0) @ geometry.normal
    rms = float(np.sqrt(np.average(residuals ** 2, weights=weight)))
    mad = float(1.4826 * np.median(np.abs(residuals - np.median(residuals))))
    sigma = max(.35, rms, mad) / max(.5, abs(float(geometry.normal @ prior.normal)))
    covariance = np.linalg.inv(information) * sigma ** 2 / max(1., effective_blocks)
    endpoint_design = np.array([[1., -.5], [1., .5]])
    anchor_covariance = endpoint_design @ covariance @ endpoint_design.T
    return dict(available=True, calibrated=False,
        model='block_effective_count_weighted_line_design', coordinate='prior_normal_offsets',
        visible_anchors=anchors.tolist(), anchor_covariance_px2=anchor_covariance.tolist(),
        anchor_std_px=np.sqrt(np.maximum(0., np.diag(anchor_covariance))).tolist(),
        midpoint_std_px=float(np.sqrt(max(0., covariance[0, 0]))),
        angle_std_rad=float(np.sqrt(max(0., covariance[1, 1])) / length),
        normal_residual_sigma_px=sigma, residual_rms_px=rms,
        effective_blocks=effective_blocks, supported_blocks=int(len(totals)),
        span_fraction=float(min(1., np.ptp(along) / length)),
        limitation='Conditional image-fit uncertainty; excludes systematic calibration/line-identity errors')
