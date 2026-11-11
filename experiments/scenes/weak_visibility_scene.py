"""Controlled weak paint, textured turf, missing paint and occlusion labels.

This generator is independent of detector predictions. Crisp painted pixels are
the labels; it does not claim to model broadcast imaging or semantic occlusion.
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from experiments.evaluation.evaluate_synthetic import SyntheticFrame, _field_texture, analytic_band
from white_line.observations import LineGeometry


def generate_weak_sequence(frames=40, shape=(192, 256), fps=30., seed=20261024):
    if frames < 8 or min(shape) < 64 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Need >=8 frames, dimensions >=64 and positive FPS")
    h, w = shape
    rng = np.random.default_rng(seed + 3071)
    scale_px = min(h / 192., w / 256.)
    base = LineGeometry([w * .44, 0], [w * .57, h - 1], 4. * scale_px, 5. * scale_px)
    texture = _field_texture(shape, rng, worn=True, feature_scale=scale_px).astype(np.float32)
    yy, xx = np.indices(shape)
    # Broad texture creates side-background variation, with small independent
    # fluctuations. The whole source is transported together with the paint.
    texture += (8 * np.sin(yy / (9 * scale_px)) + 5 * np.sin(xx / (4 * scale_px)))[..., None]
    clean = np.clip(texture, 0, 255).astype(np.uint8)
    geometric = analytic_band(shape, base)
    painted = geometric.copy()
    painted[int(h * .25):int(h * .30)] = 0
    painted[int(h * .70):int(h * .74)] = 0
    contrast = 14 + 6 * (1 + np.sin(yy / (13 * scale_px))) / 2
    # Distributed strong anchors retain a measurable line for the shared
    # upstream observer, leaving most of the visible line deliberately weak.
    anchors = (yy < h * .12) | ((yy > h * .43) & (yy < h * .57)) | (yy > h * .88)
    contrast[anchors] = 105
    source = clean.astype(np.float32)
    source[painted != 0] += contrast[painted != 0, None]
    source = np.clip(source, 0, 255).astype(np.uint8)
    # Off-line white flecks and a stripe-like grass highlight are negatives.
    for fraction, offset, radius in ((.18, 7, 2), (.62, -8, 2), (.82, 10, 3)):
        point = base.p0 + fraction * (base.p1 - base.p0) + base.normal * offset * scale_px
        cv2.circle(source, tuple(np.rint(point).astype(int)), max(1, round(radius * scale_px)), (195, 205, 190), -1)
    records, previous = [], None
    for index in range(frames):
        t = index / max(1, frames - 1)
        zoom = 1 + .04 * t
        transform = np.array([[zoom, 0., 7 * scale_px * t + (1 - zoom) * w / 2],
                              [0., zoom, -3 * scale_px * t + (1 - zoom) * h / 2], [0., 0., 1.]])
        # Nearest-neighbor scene transport keeps exact paint labels; weak-line
        # aliasing is explicitly part of the generated pixel sequence.
        frame = cv2.warpPerspective(source, transform, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
        visible = cv2.warpPerspective(painted, transform, (w, h), flags=cv2.INTER_NEAREST)
        geometry = base.transformed(transform)
        band = analytic_band(shape, geometry)
        occlusion = np.zeros(shape, np.uint8)
        event = "weak_textured_paint_with_true_gaps_and_bright_flecks"
        if .35 <= t < .65:
            center = geometry.p0 + (.35 + .12 * t) * (geometry.p1 - geometry.p0)
            x0, x1 = max(0, int(center[0] - 9 * scale_px)), min(w, int(center[0] + 9 * scale_px))
            y0, y1 = max(0, int(center[1] - 7 * scale_px)), min(h, int(center[1] + 7 * scale_px))
            occlusion[y0:y1, x0:x1] = 255
            frame[occlusion != 0] = (110, 40, 35)
            frame[y0:y0 + max(1, round(2 * scale_px)), x0:x1] = (205, 205, 205)
            visible[occlusion != 0] = 0
            event = "weak_paint_and_moving_occluder_with_white_edge"
        gain = 1 + .025 * math.sin(t * 2 * math.pi)
        frame = np.clip(frame.astype(np.float32) * gain + rng.normal(0, 1., frame.shape), 0, 255).astype(np.uint8)
        motion = None if previous is None else transform @ np.linalg.inv(previous)
        records.append(SyntheticFrame(frame, geometry, band, visible, occlusion, motion,
                                       False, event, index, index * 1000. / fps))
        previous = transform
    return records
