"""Motion-aligned pixel confidence fusion, with mandatory current evidence.

Scores are heuristics, not calibrated probabilities or compositing alpha.
The function is stateless: it never mutates evidence or previous-frame arrays.
"""
from __future__ import annotations

import math
import cv2
import numpy as np


def fuse_confidence(evidence, *, previous_confidence=None, previous_mask=None, previous_weak_age=None,
                    motion_h=None, roi_origin=(0, 0), previous_origin=(0, 0), dt_ms=33.333,
                    history_ms=90., on_threshold=.58, off_threshold=.42, max_weak_ms=100.,
                    motion_quality=1.):
    """Fuse an ROI with spatially located history using previous->current motion.

Only current eligible pixels can survive. Previously unseen pixels use current
evidence immediately, avoiding an artificial warm-up delay at disocclusions.
Interpolation is performed only at eligible coordinates, not over a full frame.
"""
    current = np.asarray(evidence.confidence, dtype=np.float32)
    search = np.asarray(evidence.search_mask)
    eligible = np.asarray(evidence.eligible, dtype=bool)
    if current.ndim != 2 or search.shape != current.shape or eligible.shape != current.shape:
        raise ValueError('Pixel evidence must have matching HxW arrays')
    confidence = np.zeros(current.shape, np.float32)
    visible = np.zeros(current.shape, np.uint8)
    weak_age = np.zeros(current.shape, np.float32)
    diagnostics = dict(history_used=False, history_pixels=0, history_weight=0.,
                       confidence_is_probability=False, temporal_alignment='previous_to_current',
                       weak_expired_pixels=0, max_weak_ms=float(max_weak_ms))
    # Sparse arithmetic avoids several full-frame float scans/temporaries. Values
    # outside eligible/search are irrelevant and are unconditionally returned zero.
    coordinates = cv2.findNonZero(eligible.astype(np.uint8))
    if coordinates is None:
        return confidence, visible, diagnostics, weak_age
    points = coordinates.reshape(-1, 2)
    points = points[search[points[:, 1], points[:, 0]] != 0]
    xs, ys = points[:, 0], points[:, 1]
    values = current[ys, xs].copy()
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Eligible pixel confidence must be finite and in [0,1]')
    threshold = np.full(len(points), on_threshold, np.float32)
    ages = np.zeros(len(points), np.float32)
    if (len(points) and motion_h is not None and previous_confidence is not None and previous_mask is not None
            and dt_ms > 0 and history_ms > 0):
        if len(points):
            # Coordinates of the current ROI -> current full frame -> previous frame.
            inverse = np.linalg.inv(np.asarray(motion_h, dtype=np.float64))
            global_points = points.astype(np.float64) + np.asarray(roi_origin)
            homogeneous = np.c_[global_points, np.ones(len(points))] @ inverse.T
            valid = np.isfinite(homogeneous).all(1) & (np.abs(homogeneous[:, 2]) > 1e-8)
            source = np.full((len(points), 2), -1., np.float32)
            source[valid] = (homogeneous[valid, :2] / homogeneous[valid, 2:]).astype(np.float32)
            source -= np.asarray(previous_origin, dtype=np.float32)
            height, width = previous_confidence.shape
            valid &= ((source[:, 0] >= 0) & (source[:, 0] <= width - 1)
                      & (source[:, 1] >= 0) & (source[:, 1] <= height - 1))
            old_confidence = np.zeros(len(points), np.float32)
            old_visible = np.zeros(len(points), np.uint8)
            old_age = np.zeros(len(points), np.float32)
            coverage = np.zeros(len(points), np.float32)
            # A zero score outside historical support means unknown, not a black
            # observation. Normalize interpolation by observed support so a
            # subpixel warp cannot erode the line by mixing confidence with zeros.
            finite_source = source[valid]
            if len(finite_source):
                sx0 = max(0, int(np.floor(finite_source[:, 0].min())))
                sy0 = max(0, int(np.floor(finite_source[:, 1].min())))
                sx1 = min(width, int(np.ceil(finite_source[:, 0].max())) + 2)
                sy1 = min(height, int(np.ceil(finite_source[:, 1].max())) + 2)
                support = (previous_confidence[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
            else:
                sx0, sy0, support = 0, 0, np.zeros((1, 1), np.float32)
            for start in range(0, len(points), 16000):
                stop = start + 16000
                mx, my = source[start:stop, 0:1], source[start:stop, 1:2]
                old_confidence[start:stop] = cv2.remap(
                    previous_confidence, mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                old_visible[start:stop] = cv2.remap(
                    previous_mask, mx, my, cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                if previous_weak_age is not None:
                    old_age[start:stop] = cv2.remap(
                        previous_weak_age, mx, my, cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                coverage[start:stop] = cv2.remap(
                    support, mx - sx0, my - sy0, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
            old_confidence /= np.maximum(coverage, 1e-6)
            old_confidence = np.clip(old_confidence, 0., 1.)
            # Unlit weak history must never delay a newly strong current pixel.
            supported_history = valid & (coverage > 0) & (old_visible != 0)
            weight = float(math.exp(-dt_ms / history_ms) * np.clip(motion_quality, 0., 1.))
            if weight > 0 and np.any(supported_history):
                local_weight = weight * coverage[supported_history]
                values[supported_history] = (local_weight * old_confidence[supported_history]
                                              + (1 - local_weight) * values[supported_history])
                threshold[supported_history & (old_visible != 0)] = off_threshold
                weak = supported_history & (current[ys, xs] < on_threshold)
                ages[weak] = old_age[weak] + dt_ms
                diagnostics.update(history_used=True, history_pixels=int(np.count_nonzero(supported_history)),
                                   history_weight=weight)
    expired = ages > max_weak_ms
    values[expired] = 0
    confidence[ys, xs] = values
    accepted = (values >= threshold) & ~expired
    visible[ys[accepted], xs[accepted]] = 255
    weak_age[ys[accepted], xs[accepted]] = ages[accepted]
    diagnostics['weak_expired_pixels'] = int(np.count_nonzero(expired))
    return confidence, visible, diagnostics, weak_age
