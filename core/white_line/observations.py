"""Coordinate-explicit line observations shared by detectors and trackers."""
from __future__ import annotations

from dataclasses import dataclass
import math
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
        if not (math.isfinite(self.p0[0]) and math.isfinite(self.p0[1])
                and math.isfinite(self.p1[0]) and math.isfinite(self.p1[1])
                and math.isfinite(self.width0) and math.isfinite(self.width1)):
            raise ValueError('LineGeometry requires finite distinct points and positive widths')
        if type(self) is LineGeometry:
            axis = self.p1 - self.p0
            length = math.sqrt(axis.dot(axis))
        else:
            length = self.length
        if length < 1e-6 or min(self.width0, self.width1) <= 0:
            raise ValueError('LineGeometry requires finite distinct points and positive widths')

    @property
    def length(self):
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def direction(self):
        axis = self.p1 - self.p0
        return axis / (np.linalg.norm(axis) if type(self) is LineGeometry else self.length)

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
        if type(self) is not LineGeometry or not isinstance(dx, (int, np.integer)) or not isinstance(dy, (int, np.integer)):
            return self.transformed(np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]]))
        dx, dy = float(dx), float(dy)
        x0, y0 = self.p0.tolist()
        x1, y1 = self.p1.tolist()
        local0, local1 = (x0 + dx, y0 + dy), (x1 + dx, y1 + dy)
        axis = np.array((local1[0] - local0[0], local1[1] - local0[1]))
        length = math.sqrt(axis.dot(axis))
        if length < 1e-6:
            raise ValueError('Motion collapses the line')
        # Reproject the translated paint edges as in transformed(). Keeping
        # the arithmetic at half-pixel boundaries matters for hard alpha.
        local_normal = np.array((-axis[1], axis[0])) / length
        nx, ny = self.normal.tolist()
        def edge(x, y, width):
            u, v = (.5 * width) * nx, (.5 * width) * ny
            return ((x + u + dx) - (x - u + dx), (y + v + dy) - (y - v + dy))
        edges = np.array((edge(x0, y0, self.width0), edge(x1, y1, self.width1)))
        w0, w1 = np.abs(edges @ local_normal)
        return LineGeometry(local0, local1, max(.5, w0), max(.5, w1))

    def aligned_to(self, reference):
        if self.direction @ reference.direction < 0:
            return LineGeometry(self.p1, self.p0, self.width1, self.width0)
        return LineGeometry(self.p0, self.p1, self.width0, self.width1)

    def to_dict(self):
        return dict(p0=self.p0.tolist(), p1=self.p1.tolist(), width0=self.width0,
                    width1=self.width1)
