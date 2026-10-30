"""Frozen EMA/post-fit formulas from full_line.py at bffc10c.

Only the EMA body is retained; the unchanged adaptive branch is not exercised.
"""
import math
import numpy as np

from white_line.observations import LineGeometry
from white_line.projected_regions import _clip_segment

SOURCE_COMMIT = 'bffc10cae862d6b4c4354a18fa03467b9b38f56c'


def _normal_offsets(line, points, normal):
    line_normal = line.normal
    denominator = float(line_normal @ normal)
    if abs(denominator) < .5:
        raise ValueError('Line direction is inconsistent with its physical prior')
    return -((points - line.p0) @ line_normal) / denominator


def rigid_correction(prior, stable, reference):
    stable = stable.aligned_to(prior)
    prior_direction, stable_direction, stable_normal = prior.direction, stable.direction, stable.normal
    reference = prior.p0 + float((reference - prior.p0) @ prior_direction) * prior_direction
    cosine = float(prior_direction @ stable_direction)
    sine = float(prior_direction[0] * stable_direction[1] - prior_direction[1] * stable_direction[0])
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    offset = float((stable.p0 - reference) @ stable_normal) * stable_normal
    matrix = np.eye(3)
    matrix[:2, :2] = rotation
    matrix[:2, 2] = reference + offset - rotation @ reference
    return matrix


def track_ema(self, prior, observed, old, motion, dt, shape, observation_age_ms=None):
    anchors = _clip_segment(np.stack((prior.p0, prior.p1)), 0, 0, shape[1] - 1, shape[0] - 1)
    if anchors is None or np.linalg.norm(anchors[1] - anchors[0]) < 2:
        return prior, dict(observation_used=False, history_used=False, reason='insufficient_visible_parent')
    current = np.zeros(2)
    reliable = observed is not None and observed.geometry is not None and observed.confidence >= .25
    if reliable:
        current = _normal_offsets(observed.geometry, anchors, prior.normal)
        if np.max(np.abs(current)) > self.max_offset_px * 1.5:
            reliable = False
            current[:] = 0
    detail = dict(observation_used=bool(reliable), history_used=False,
                  observation_age_ms=0. if reliable else observation_age_ms,
                  holding_missing_observation=False)
    if old is not None and motion is not None:
        try:
            predicted = old.transformed(motion).aligned_to(prior)
            offsets = _normal_offsets(predicted, anchors, prior.normal)
            if np.max(np.abs(offsets)) <= max(20., 4 * prior.width):
                holding = (not reliable and observation_age_ms is not None
                    and self.observation_hold_ms > 0
                    and observation_age_ms <= self.observation_hold_ms)
                gain = (0. if holding else 1 - math.exp(-dt /
                    (self.geometry_tau_ms * (1. if reliable else 2.))))
                current = offsets + gain * (current - offsets)
                detail.update(history_used=True, update_weight=gain,
                              holding_missing_observation=holding)
            else:
                detail['history_rejected'] = 'large_projection_motion_disagreement'
        except ValueError:
            detail['history_rejected'] = 'invalid_motion_geometry'
    current = np.clip(current, -self.max_offset_px, self.max_offset_px)
    stable = LineGeometry(*(anchors + current[:, None] * prior.normal), prior.width0, prior.width1)
    detail['anchor_normal_offsets_px'] = current.tolist()
    return stable, detail


def corners(corrected, geometry, radius, extension):
    return np.concatenate([corrected + sign * radius * geometry.normal
        + end_sign * extension * geometry.direction
        for sign in (-1, 1) for end_sign in (-1, 1)])
