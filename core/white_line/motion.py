"""Bounded sparse background motion for the single-line video prototype.

Masks are valid-background masks (nonzero means usable). Estimated confidence
is a diagnostic quality score, not a calibrated probability. A lone line cannot
constrain camera motion; spatially distributed two-dimensional support is required.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MotionEstimate:
    matrix: np.ndarray | None
    valid: bool
    reason: str
    source: str = "lk_affine"
    confidence: float = 0.0
    tracked: int = 0
    inliers: int = 0
    coverage: float = 0.0
    residual_px: float | None = None

    def to_dict(self):
        return {
            "matrix": None if self.matrix is None else self.matrix.tolist(),
            "valid": self.valid, "reason": self.reason, "source": self.source,
            "confidence": self.confidence, "tracked": self.tracked,
            "inliers": self.inliers, "coverage": self.coverage,
            "residual_px": self.residual_px,
        }


def _gray(image, max_edge):
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    size = (max(2, round(width * scale)), max(2, round(height * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Actual x/y scales matter when resize rounds the two dimensions differently.
    return gray, np.diag([size[0] / width, size[1] / height, 1.0])


def _mask(mask, size):
    if mask is None:
        return None
    return cv2.resize((mask != 0).astype(np.uint8) * 255, size,
                      interpolation=cv2.INTER_NEAREST)


def estimate_background_motion(previous, current, previous_mask=None,
                               current_mask=None, max_edge=640):
    """Estimate previous->current similarity motion with LK and RANSAC.

This lightweight prototype uses partial affine motion, not a general projective
camera model. An externally supplied homography is preferred when available.
"""
    if previous.shape != current.shape:
        return MotionEstimate(None, False, "shape_changed")
    if max_edge < 32:
        raise ValueError("max_edge must be at least 32")
    old, resize = _gray(previous, max_edge)
    new, _ = _gray(current, max_edge)
    allowed_old = _mask(previous_mask, (old.shape[1], old.shape[0]))
    allowed_new = _mask(current_mask, (new.shape[1], new.shape[0]))
    points = cv2.goodFeaturesToTrack(old, maxCorners=300, qualityLevel=.01,
                                     minDistance=7, mask=allowed_old, blockSize=7)
    if points is None or len(points) < 10:
        return MotionEstimate(None, False, "insufficient_background_features")
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01))
    moved, ok_forward, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, **options)
    if moved is None:
        return MotionEstimate(None, False, "forward_flow_failed")
    returned, ok_backward, _ = cv2.calcOpticalFlowPyrLK(new, old, moved, None, **options)
    if returned is None:
        return MotionEstimate(None, False, "backward_flow_failed")
    source, target = points.reshape(-1, 2), moved.reshape(-1, 2)
    valid = ((ok_forward.ravel() != 0) & (ok_backward.ravel() != 0) &
             np.isfinite(target).all(1) & np.isfinite(returned.reshape(-1, 2)).all(1))
    valid &= np.linalg.norm(returned.reshape(-1, 2) - source, axis=1) <= 1.25
    valid &= ((target[:, 0] >= 0) & (target[:, 0] < new.shape[1] - 1) &
              (target[:, 1] >= 0) & (target[:, 1] < new.shape[0] - 1))
    if allowed_new is not None:
        ids = np.flatnonzero(valid)
        xy = np.rint(target[ids]).astype(int)
        valid[ids] &= allowed_new[xy[:, 1], xy[:, 0]] != 0
    source, target = source[valid], target[valid]
    count = len(source)
    if count < 10:
        return MotionEstimate(None, False, "insufficient_consistent_flow", tracked=count)
    affine, selected = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.,
        maxIters=500, confidence=.99, refineIters=5)
    if affine is None or selected is None:
        return MotionEstimate(None, False, "affine_fit_failed", tracked=count)
    selected = selected.ravel() != 0
    support = source[selected]
    inliers = len(support)
    coverage = (float(cv2.contourArea(cv2.convexHull(support.astype(np.float32)))) /
                (old.shape[0] * old.shape[1])) if inliers >= 3 else 0.
    span = np.ptp(support, axis=0) / np.array([old.shape[1], old.shape[0]]) if inliers else [0, 0]
    if inliers < 8 or inliers / count < .55 or coverage < .015 or min(span) < .12:
        return MotionEstimate(None, False, "insufficient_spatial_support", tracked=count,
                              inliers=inliers, coverage=coverage)
    predicted = support @ affine[:, :2].T + affine[:, 2]
    residual = float(np.median(np.linalg.norm(predicted - target[selected], axis=1)))
    scale = float(np.sqrt(abs(np.linalg.det(affine[:, :2]))))
    if not .65 <= scale <= 1.5 or residual > 2.:
        return MotionEstimate(None, False, "implausible_or_inaccurate_motion", tracked=count,
                              inliers=inliers, coverage=coverage, residual_px=residual)
    small_h = np.vstack([affine, [0., 0., 1.]])
    matrix = np.linalg.inv(resize) @ small_h @ resize
    quality = float(np.clip((inliers / count) * min(1., coverage / .15) /
                            (1. + residual), 0., 1.))
    return MotionEstimate(matrix, True, "ok", confidence=quality, tracked=count,
                          inliers=inliers, coverage=coverage, residual_px=residual)
