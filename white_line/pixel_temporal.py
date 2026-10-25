"""Motion-aligned pixel confidence fusion, with mandatory current evidence.

Scores are heuristics, not calibrated probabilities or compositing alpha.
The function is stateless: it never mutates evidence or previous-frame arrays.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class PendingEvidence:
    """Bounded duration/count of consecutively aligned structural evidence.

    These arrays describe confirmation, not paint probability. They are new
    arrays on every call; previous state is never modified.
    """
    age_ms: np.ndarray
    observations: np.ndarray
    # Mature evidence may survive a small score/structure dip for a bounded
    # interval. Zero evidence is never retained; this is not an occlusion cache.
    lapse_ms: np.ndarray | None = None


def fuse_confidence(evidence, *, previous_confidence=None, previous_mask=None, previous_weak_age=None,
                    motion_h=None, roi_origin=(0, 0), previous_origin=(0, 0), dt_ms=33.333,
                    history_ms=90., on_threshold=.58, off_threshold=.42, max_weak_ms=100.,
                    motion_quality=1., previous_pending=None, return_pending=False,
                    pending_confirm_ms=60., pending_min_observations=3,
                    pending_min_motion_quality=.65, pending_min_coverage=.75,
                    pending_structure_threshold=.6, pending_max_gap_ms=80.):
    """Fuse an ROI with spatially located history using previous->current motion.

Only current eligible pixels can survive. Previously unseen pixels use current
evidence immediately, avoiding an artificial warm-up delay at disocclusions.
Interpolation is performed only at eligible coordinates, not over a full frame.

Optional image-derived structural support can confirm never-visible weak
pixels after at least three observations spanning 60 ms. Confirmation requires
positive current evidence and reliable motion on every interval; it saturates
instead of integrating brightness indefinitely. Mature structure may tolerate a
small positive-score dip for at most max_weak_ms; missing structure immediately
clears pending state. Current ineligibility always removes history. Bilinear
visible coverage supplements nearest-neighbour mask support at half-pixel ties.
This retains the original support at slanted corners while repairing parity-
dependent holes; neither path can retain pixels without current positive evidence.
The default four-tuple remains compatible; return_pending=True adds a fifth
PendingEvidence (or None when no structural-support field exists).
"""
    if (not math.isfinite(pending_confirm_ms) or pending_confirm_ms <= 0
            or not math.isfinite(pending_max_gap_ms) or pending_max_gap_ms <= 0
            or not isinstance(pending_min_observations, (int, np.integer))
            or not 2 <= pending_min_observations <= 255
            or not 0 < pending_min_motion_quality <= 1
            or not 0 < pending_min_coverage <= 1
            or not 0 < pending_structure_threshold <= 1):
        raise ValueError('Pending confirmation parameters are invalid')
    current = np.asarray(evidence.confidence, dtype=np.float32)
    search = np.asarray(evidence.search_mask)
    eligible = np.asarray(evidence.eligible, dtype=bool)
    if current.ndim != 2 or search.shape != current.shape or eligible.shape != current.shape:
        raise ValueError('Pixel evidence must have matching HxW arrays')
    confidence = np.zeros(current.shape, np.float32)
    visible = np.zeros(current.shape, np.uint8)
    weak_age = np.zeros(current.shape, np.float32)
    structural = getattr(evidence, 'structural_support', None)
    pending = None
    if structural is not None:
        structural = np.asarray(structural)
        if structural.shape != current.shape:
            raise ValueError('Structural support must have the pixel evidence shape')
        pending = PendingEvidence(np.zeros(current.shape, np.float32),
                                  np.zeros(current.shape, np.uint8))
    def result():
        values = (confidence, visible, diagnostics, weak_age)
        return values + (pending,) if return_pending else values
    diagnostics = dict(history_used=False, history_pixels=0, history_weight=0.,
                       confidence_is_probability=False, temporal_alignment='previous_to_current',
                       weak_expired_pixels=0, max_weak_ms=float(max_weak_ms),
                       pending_pixels=0, pending_confirmed_pixels=0,
                       pending_newly_accepted_pixels=0,
                       pending_lapse_pixels=0, fractional_history_pixels=0,
                       pending_confirm_ms=float(pending_confirm_ms))
    # Sparse arithmetic avoids several full-frame float scans/temporaries. Values
    # outside eligible/search are irrelevant and are unconditionally returned zero.
    coordinates = cv2.findNonZero(eligible.astype(np.uint8))
    if coordinates is None:
        return result()
    points = coordinates.reshape(-1, 2)
    points = points[search[points[:, 1], points[:, 0]] != 0]
    xs, ys = points[:, 0], points[:, 1]
    values = current[ys, xs].copy()
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Eligible pixel confidence must be finite and in [0,1]')
    # A callback may leave eligible=True while returning no positive evidence.
    # Never let past confidence resurrect those explicitly zero-score pixels.
    positive = values > 0
    points, values = points[positive], values[positive]
    xs, ys = points[:, 0], points[:, 1]
    threshold = np.full(len(points), on_threshold, np.float32)
    ages = np.zeros(len(points), np.float32)
    raw_values = values.copy()
    candidates = np.zeros(len(points), bool)
    hold_candidates = np.zeros(len(points), bool)
    held = np.zeros(len(points), bool)
    pending_ages = np.zeros(len(points), np.float32)
    pending_counts = np.zeros(len(points), np.uint8)
    pending_lapses = np.zeros(len(points), np.float32)
    old_visible = np.zeros(len(points), np.float32)
    if structural is not None:
        structure_values = structural[ys, xs]
        if (not np.isfinite(structure_values).all()
                or np.any((structure_values < 0) | (structure_values > 1))):
            raise ValueError('Structural support must be finite and in [0,1]')
        candidates = (structure_values >= pending_structure_threshold) & (raw_values >= off_threshold)
        hold_candidates = ((structure_values >= .75 * pending_structure_threshold)
                           & (raw_values >= .9 * off_threshold))
        pending_counts[candidates] = 1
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
            old_visible = np.zeros(len(points), np.float32)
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
                visible_support = previous_mask[sy0:sy1, sx0:sx1].astype(np.float32) / 255.
            else:
                sx0, sy0, support = 0, 0, np.zeros((1, 1), np.float32)
                visible_support = support
            for start in range(0, len(points), 16000):
                stop = start + 16000
                mx, my = source[start:stop, 0:1], source[start:stop, 1:2]
                old_confidence[start:stop] = cv2.remap(
                    previous_confidence, mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                old_visible[start:stop] = cv2.remap(
                    visible_support, mx - sx0, my - sy0, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                if previous_weak_age is not None:
                    old_age[start:stop] = cv2.remap(
                        previous_weak_age, mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                coverage[start:stop] = cv2.remap(
                    support, mx - sx0, my - sy0, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
            old_confidence /= np.maximum(coverage, 1e-6)
            old_confidence = np.clip(old_confidence, 0., 1.)
            # The age map has zeros outside the old visible mask. Normalization
            # prevents a half-pixel edge from repeatedly halving its lifetime.
            old_age /= np.maximum(old_visible, 1e-6)
            # Preserve nearest support at diagonal corners: its selected pixel
            # may carry less than half the bilinear footprint. Bilinear >= .5
            # additionally repairs odd/even tie holes, without using weak
            # coverage alone to expand onto a neighbouring background pixel.
            nearest_x = np.rint(np.clip(source[:, 0], 0, width - 1)).astype(np.intp)
            nearest_y = np.rint(np.clip(source[:, 1], 0, height - 1)).astype(np.intp)
            nearest_visible = previous_mask[nearest_y, nearest_x] != 0
            # Unlit weak history must never delay a newly strong current pixel.
            supported_history = (valid & (coverage > 0)
                                 & ((old_visible >= .5) | nearest_visible))
            weight = float(math.exp(-dt_ms / history_ms) * np.clip(motion_quality, 0., 1.))
            if weight > 0 and np.any(supported_history):
                local_weight = weight * coverage[supported_history]
                values[supported_history] = (local_weight * old_confidence[supported_history]
                                              + (1 - local_weight) * values[supported_history])
                threshold[supported_history] = off_threshold
                weak = supported_history & (current[ys, xs] < on_threshold)
                ages[weak] = old_age[weak] + dt_ms
                diagnostics.update(history_used=True, history_pixels=int(np.count_nonzero(supported_history)),
                                   history_weight=weight,
                                   fractional_history_pixels=int(np.count_nonzero(
                                       supported_history & (old_visible < 1.))))
            # Pending confirmation uses its own support, because positive
            # confidence alone also includes unstructured grass fluctuations.
            # Remap only current weak candidates, keeping this cost proportional
            # to the narrow line region, not the source image's dimensions.
            current_candidates = (candidates | hold_candidates) & valid
            if (previous_pending is not None and pending is not None
                    and motion_quality >= pending_min_motion_quality
                    and dt_ms <= pending_max_gap_ms and np.any(current_candidates)):
                if (previous_pending.age_ms.shape != previous_confidence.shape
                        or previous_pending.observations.shape != previous_confidence.shape):
                    raise ValueError('Pending history must match previous confidence shape')
                if (previous_pending.lapse_ms is not None
                        and previous_pending.lapse_ms.shape != previous_confidence.shape):
                    raise ValueError('Pending lapse history must match previous confidence shape')
                candidate_indices = np.flatnonzero(current_candidates)
                pending_support = (previous_pending.observations[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
                count_field = previous_pending.observations[sy0:sy1, sx0:sx1].astype(np.float32)
                for start in range(0, len(candidate_indices), 16000):
                    selected = candidate_indices[start:start + 16000]
                    mx, my = source[selected, 0:1], source[selected, 1:2]
                    support_coverage = cv2.remap(
                        pending_support, mx - sx0, my - sy0, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                    prior_count = cv2.remap(
                        count_field, mx - sx0, my - sy0, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                    prior_age = cv2.remap(
                        previous_pending.age_ms, mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                    prior_lapse = np.zeros(len(selected), np.float32)
                    if previous_pending.lapse_ms is not None:
                        prior_lapse = cv2.remap(
                            previous_pending.lapse_ms, mx, my, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)
                    normalizer = np.maximum(support_coverage, 1e-6)
                    prior_count /= normalizer
                    prior_age /= normalizer
                    prior_lapse /= normalizer
                    mature = ((prior_count >= pending_min_observations - 1e-5)
                              & (prior_age >= pending_confirm_ms - 1e-4)
                              & (old_visible[selected] >= .5))
                    # New weak support still requires 75% coverage. Only an
                    # already-confirmed visible line may cross a half-pixel
                    # sampling footprint, with renewed current structure.
                    adequate = ((support_coverage >= pending_min_coverage)
                                | (mature & (support_coverage >= .5)))
                    continues = candidates[selected] & adequate & (prior_count >= 1.)
                    continued = selected[continues]
                    pending_ages[continued] = np.minimum(pending_confirm_ms,
                                                        prior_age[continues] + dt_ms)
                    pending_counts[continued] = np.minimum(pending_min_observations,
                        np.floor(prior_count[continues] + 1e-5).astype(np.int32) + 1).astype(np.uint8)
                    lapsing = (hold_candidates[selected] & ~candidates[selected]
                               & mature & adequate & (prior_lapse + dt_ms <= max_weak_ms))
                    continued = selected[lapsing]
                    held[continued] = True
                    pending_ages[continued] = pending_confirm_ms
                    pending_counts[continued] = pending_min_observations
                    pending_lapses[continued] = prior_lapse[lapsing] + dt_ms
    confirmed = ((candidates | held) & (pending_ages >= pending_confirm_ms)
                 & (pending_counts >= pending_min_observations))
    # Confirmation rests on renewed current image structure, so it can sustain
    # a real weak line without the old 100 ms expire/reappear cycle. As soon as
    # structure fails, this path disappears and the normal weak-age clock runs.
    threshold[confirmed] = off_threshold
    values[confirmed] = np.maximum(values[confirmed], raw_values[confirmed])
    ages[confirmed] = pending_lapses[confirmed]
    if pending is not None:
        pending.age_ms[ys, xs] = pending_ages
        pending.observations[ys, xs] = pending_counts
        # Most frames need no lapse map. Avoid another HxW allocation on the
        # ordinary path, while retaining independent immutable state ownership.
        if np.any(held):
            lapse_map = np.zeros(current.shape, np.float32)
            lapse_map[ys, xs] = pending_lapses
            pending = PendingEvidence(pending.age_ms, pending.observations, lapse_map)
    diagnostics['pending_pixels'] = int(np.count_nonzero(
        candidates & ~confirmed & (raw_values < on_threshold)))
    diagnostics['pending_confirmed_pixels'] = int(np.count_nonzero(confirmed))
    diagnostics['pending_newly_accepted_pixels'] = int(np.count_nonzero(
        confirmed & (old_visible < .5) & (raw_values < on_threshold)))
    diagnostics['pending_lapse_pixels'] = int(np.count_nonzero(held))
    expired = ages > max_weak_ms
    values[expired] = 0
    confidence[ys, xs] = values
    accepted = (values >= threshold) & ~expired
    visible[ys[accepted], xs[accepted]] = 255
    weak_age[ys[accepted], xs[accepted]] = ages[accepted]
    diagnostics['weak_expired_pixels'] = int(np.count_nonzero(expired))
    return result()
