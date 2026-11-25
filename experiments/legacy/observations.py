"""Mask fitting and infinite-line geometry for historical ROI experiments."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from white_line.observations import LineGeometry


@dataclass
class LineObservation:
    geometry: LineGeometry | None
    confidence: float
    support: float
    residual_px: float
    reason: str = ''

    def to_dict(self):
        return dict(geometry=None if self.geometry is None else self.geometry.to_dict(),
                    confidence=float(self.confidence), support=float(self.support),
                    residual_px=float(self.residual_px), reason=self.reason)


def clip_geometry(geometry, shape):
    """Intersect the infinite centreline with an image rectangle, extending if needed."""
    h, w = shape[:2]
    if h < 2 or w < 2:
        return None
    p, d = geometry.p0, geometry.direction
    lower, upper = -np.inf, np.inf
    for axis, maximum in ((0, w - 1), (1, h - 1)):
        if abs(d[axis]) < 1e-9:
            if not 0 <= p[axis] <= maximum:
                return None
        else:
            t0, t1 = -p[axis] / d[axis], (maximum - p[axis]) / d[axis]
            lower, upper = max(lower, min(t0, t1)), min(upper, max(t0, t1))
    if upper - lower < 1:
        return None
    ends = p + np.array([lower, upper])[:, None] * d
    widths = geometry.widths_at(ends)
    return LineGeometry(ends[0], ends[1], *widths)


def render_band(shape, geometry):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    if geometry is None:
        return mask
    line = clip_geometry(geometry, shape)
    if line is None:
        return mask
    n, d = line.normal, line.direction
    h, w = shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]])
    projections = (corners - line.p0) @ d
    p0 = line.p0 + (projections.min() - 1) * d
    p1 = line.p0 + (projections.max() + 1) * d
    width0, width1 = line.widths_at([p0, p1])
    polygon = np.array([p0 + n * width0 / 2, p1 + n * width1 / 2,
                        p1 - n * width1 / 2, p0 - n * width0 / 2])
    # Fixed-point rasterization keeps subpixel geometry; mask remains strictly binary.
    cv2.fillConvexPoly(mask, np.round(polygon * 16).astype(np.int32), 255, shift=4)
    return mask


def geometry_from_mask(mask):
    ys, xs = np.nonzero(mask)
    if xs.size < 6:
        return None
    points = np.column_stack([xs, ys]).astype(np.float64)
    center = points.mean(axis=0)
    covariance = (points - center).T @ (points - center) / len(points)
    values, vectors = np.linalg.eigh(covariance)
    if values[1] < 4 or values[1] < 3 * max(values[0], .1):
        return None
    direction = vectors[:, 1]
    if direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
    t = (points - center) @ direction
    span = float(t.max() - t.min())
    # Area/length is a pixel-coverage estimate, used only to seed local refinement.
    width = max(1., len(points) / (span + 1.))
    return LineGeometry(center + t.min() * direction, center + t.max() * direction,
                        width, width)


def blend_geometry(predicted, observed, alpha):
    """Blend corresponding positions, avoiding endpoint/angle sign discontinuities."""
    alpha = float(np.clip(alpha, 0, 1))
    observed = observed.aligned_to(predicted)
    old_points = np.stack([predicted.p0, predicted.p1])
    positions = observed.p0 + ((old_points - observed.p0) @ observed.direction)[:, None] * observed.direction
    widths = observed.widths_at(positions)
    new_points = (1 - alpha) * old_points + alpha * positions
    widths = (1 - alpha) * np.array([predicted.width0, predicted.width1]) + alpha * widths
    return LineGeometry(new_points[0], new_points[1], *widths)
