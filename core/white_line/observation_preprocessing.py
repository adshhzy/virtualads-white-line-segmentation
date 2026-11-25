"""Per-call shared image preparation and geometric observation uncertainty.

Prepared frames belong to one processing call, not cross-frame caches. Eager
contexts own gray/mask snapshots; local contexts borrow immutable caller inputs
for the synchronous call and materialize only each sampled source rectangle.
The covariance is a conservative block-based diagnostic, not a calibrated
probability or a promise that a systematically wrong line will be detected.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from time import perf_counter

import cv2
import numpy as np


def validate_observation_frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 2):
        raise ValueError('frame_bgr must be nonempty uint8 HxWx3 BGR')


def validate_input_layout(frame_shape, occlusion_dtype):
    """Normalize startup metadata without allocating an image or loading workers."""
    if (not isinstance(frame_shape, (tuple, list)) or len(frame_shape) != 3
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
                   for v in frame_shape) or min(frame_shape[:2]) < 2 or frame_shape[2] != 3):
        raise ValueError('frame_shape must be integer HxWx3 with H and W at least two')
    shape = tuple(map(int, frame_shape))
    dtype = None
    if occlusion_dtype is not None:
        try:
            dtype = np.dtype(occlusion_dtype)
        except (TypeError, ValueError) as error:
            raise ValueError('occlusion_dtype must be a real boolean/integer/float dtype') from error
        if dtype.kind not in 'buif':
            raise ValueError('occlusion_dtype must be a real boolean/integer/float dtype')
    if math.prod(shape[:2]) * max(3, dtype.itemsize if dtype is not None else 0) > np.iinfo(np.intp).max:
        raise ValueError('Shared input shape exceeds addressable memory')
    return shape, dtype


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


@dataclass(frozen=True, init=False)
class LocalObservationFrame:
    """Borrowed inputs for a synchronous call; tile outputs own their arrays.

    The caller must not write frame/mask storage until processing returns. There
    is no mutable cache, so independent observers may sample this context in
    parallel. Mask validity is checked once before any observer starts.
    """
    source_frame: np.ndarray = field(repr=False)
    occlusion_mask: np.ndarray | None = field(repr=False)
    frame_shape: tuple
    preparation_ms: float

    def __init__(self):
        raise TypeError('Use prepare_local_observation_frame to create a validated frame context')


def prepare_local_observation_frame(frame_bgr, *, occlusion_mask=None):
    """Validate once without converting/copying unused full-frame pixels."""
    started = perf_counter()
    validate_observation_frame(frame_bgr)
    shape = frame_bgr.shape[:2]
    if occlusion_mask is not None and (not isinstance(occlusion_mask, np.ndarray)
            or occlusion_mask.shape != shape or occlusion_mask.dtype.kind not in 'buif'
            or (occlusion_mask.dtype.kind == 'f' and not np.isfinite(occlusion_mask).all())):
        raise ValueError('occlusion_mask must be finite real full-frame HxW')
    result = object.__new__(LocalObservationFrame)
    for key, value in dict(source_frame=frame_bgr, occlusion_mask=occlusion_mask,
            frame_shape=tuple(frame_bgr.shape),
            preparation_ms=(perf_counter()-started)*1000.).items():
        object.__setattr__(result, key, value)
    return result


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


def resolve_observation_frame(frame_bgr, prepared, *, occlusion_mask=None, gray_image=None,
                              allow_local=False):
    validate_observation_frame(frame_bgr)
    if prepared is None:
        return prepare_observation_frame(frame_bgr, occlusion_mask=occlusion_mask, gray_image=gray_image)
    if occlusion_mask is not None or gray_image is not None:
        raise ValueError('prepared cannot be combined with raw occlusion_mask or gray_image')
    if (not isinstance(prepared, (PreparedObservationFrame, LocalObservationFrame))
            or prepared.source_frame is not frame_bgr or prepared.frame_shape != tuple(frame_bgr.shape)):
        raise ValueError('prepared must belong to this exact frame and shape')
    if isinstance(prepared, LocalObservationFrame) and not allow_local:
        raise ValueError('This observer does not support local observation contexts')
    return prepared


def sample_observation_tile(prepared, mx, my):
    """Return original gray samples and validity, with uint8 remap rounding.

    Integer crop offsets preserve the fractional parts of relevant float32 map
    values. Retain float maps: OpenCV's IPP float-map remap can use a different
    interpolation kernel than its fixed-point map path. Grayscale conversion
    precedes remapping, matching the eager implementation.
    """
    if not isinstance(prepared, (PreparedObservationFrame, LocalObservationFrame)):
        raise ValueError('Expected a prepared observation frame')
    if (not isinstance(mx, np.ndarray) or not isinstance(my, np.ndarray)
            or mx.dtype != np.float32 or my.dtype != np.float32
            or mx.ndim != 2 or my.shape != mx.shape or not mx.size):
        raise ValueError('Tile maps must be equal nonempty float32 2D arrays')
    height, width = prepared.frame_shape[:2]
    valid = (mx >= 0) & (mx <= width - 1) & (my >= 0) & (my <= height - 1)
    if isinstance(prepared, PreparedObservationFrame):
        if prepared.blocked is not None:
            blocked = cv2.remap(prepared.blocked, mx, my, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT)
            valid &= blocked == 0
        tile = cv2.remap(prepared.gray, mx, my, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        return tile, valid.astype(np.float32)

    # Bilinear interpolation can read base+1 on either axis. Clipping the source
    # rectangle retains the same zero-border contribution as a full-frame map.
    def bounds(values, limit):
        lower, upper = float(values.min()), float(values.max())
        if not math.isfinite(lower) or not math.isfinite(upper):
            # Preserve remap's handling of any exceptional coordinate instead
            # of making a nonfinite bound an invalid slice or integer cast.
            return 0, limit
        return max(0, min(limit, math.floor(lower))), max(0, min(limit, math.floor(upper) + 2))
    x0, x1 = bounds(mx, width)
    y0, y1 = bounds(my, height)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(mx.shape, np.float32), valid.astype(np.float32)
    local_mx, local_my = mx - np.float32(x0), my - np.float32(y0)
    source = prepared.source_frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    tile = cv2.remap(gray, local_mx, local_my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
    if prepared.occlusion_mask is not None:
        blocked_source = (prepared.occlusion_mask[y0:y1, x0:x1] != 0).astype(np.float32)
        blocked = cv2.remap(blocked_source, local_mx, local_my, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
        valid &= blocked == 0
    return tile, valid.astype(np.float32)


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
