"""Coordinate-explicit line observations shared by detectors and trackers."""
from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class LineGeometry:
    p0: np.ndarray
    p1: np.ndarray
    width0: float
    width1: float

    def __post_init__(self):
        self.p0 = np.asarray(self.p0, dtype=np.float64).reshape(2).copy()
        self.p1 = np.asarray(self.p1, dtype=np.float64).reshape(2).copy()
        self.width0, self.width1 = float(self.width0), float(self.width1)
        if (not (math.isfinite(self.p0[0]) and math.isfinite(self.p0[1])
                and math.isfinite(self.p1[0]) and math.isfinite(self.p1[1])
                and math.isfinite(self.width0) and math.isfinite(self.width1))
                or self.length < 1e-6 or min(self.width0, self.width1) <= 0):
            raise ValueError('LineGeometry requires finite distinct points and positive widths')

    @property
    def length(self):
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def direction(self):
        return (self.p1 - self.p0) / self.length

    @property
    def normal(self):
        d = self.direction
        return np.array([-d[1], d[0]])

    @property
    def midpoint(self):
        return (self.p0 + self.p1) * .5

    @property
    def width(self):
        return (self.width0 + self.width1) * .5

    def widths_at(self, points):
        if type(self) is LineGeometry:
            length = self.length
            direction = (self.p1 - self.p0) / length
            t = (np.asarray(points) - self.p0) @ direction / length
        else:
            t = (np.asarray(points) - self.p0) @ self.direction / self.length
        return np.clip(self.width0 + t * (self.width1 - self.width0), .5, 4096)

    def transformed(self, matrix):
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape == (2, 3):
            matrix = np.vstack([matrix, [0, 0, 1]])
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError('Motion transform must be finite 3x3 or 2x3')
        points = np.stack([self.p0, self.p1])
        widths = np.array([self.width0, self.width1])[:, None]
        if type(self) is LineGeometry:
            source_normal = self.normal
            all_points = np.vstack([points, points + .5 * widths * source_normal,
                                    points - .5 * widths * source_normal])
        else:
            all_points = np.vstack([points, points + .5 * widths * self.normal,
                                    points - .5 * widths * self.normal])
        homogeneous = np.c_[all_points, np.ones(6)] @ matrix.T
        if np.any(np.abs(homogeneous[:, 2]) < 1e-7):
            raise ValueError('Line projects onto the homography horizon')
        warped = homogeneous[:, :2] / homogeneous[:, 2:]
        direction = warped[1] - warped[0]
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            raise ValueError('Motion collapses the line')
        normal = np.array([-direction[1], direction[0]]) / norm
        new_widths = np.abs((warped[2:4] - warped[4:6]) @ normal)
        return LineGeometry(warped[0], warped[1], max(.5, new_widths[0]),
                            max(.5, new_widths[1]))

    def translated(self, dx, dy):
        return self.transformed(np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]]))

    def aligned_to(self, reference):
        if self.direction @ reference.direction < 0:
            return LineGeometry(self.p1, self.p0, self.width1, self.width0)
        return LineGeometry(self.p0, self.p1, self.width0, self.width1)

    def to_dict(self):
        return dict(p0=self.p0.tolist(), p1=self.p1.tolist(), width0=self.width0,
                    width1=self.width1)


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
