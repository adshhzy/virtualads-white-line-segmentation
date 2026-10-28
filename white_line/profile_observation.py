"""Finite centre observations from local normal profiles, optionally after LSD.

Profiles locate the centre of locally brighter paint with two observed edges.
Their apparent widths only reject implausible candidates: they never update
geometry widths or masquerade as warm-up width measurements. The hybrid path
requires successful LSD and retains its independent double-edge width samples.
"""
from __future__ import annotations

import copy
import math
from time import perf_counter

import cv2
import numpy as np

from .block_lsd import BlockLineObservation, _robust_weighted_svd, observe_full_line
from .observation_preprocessing import resolve_observation_frame, line_observation_uncertainty
from .observations import LineGeometry
from .projected_regions import _clip_segment


def _visible(prior, shape, search_radius):
    return _clip_segment(np.stack((prior.p0, prior.p1)), -search_radius, -search_radius,
                         shape[1]-1+search_radius, shape[0]-1+search_radius)


def _validate(prior, scales, normal_step):
    if not isinstance(prior, LineGeometry):
        raise ValueError('prior must be a full-frame LineGeometry')
    prior = LineGeometry(prior.p0, prior.p1, prior.width0, prior.width1)
    if not math.isfinite(prior.length) or any(not math.isfinite(v) or v <= 0 for v in scales):
        raise ValueError('Profile geometry/scales must be finite and positive')
    if not .25 <= normal_step <= 2.:
        raise ValueError('normal_step_px must be in [.25,2]')
    return prior


def _masked_row_median(values, valid):
    """Median of nonempty bounded image/offset row subsets, without MaskedArray."""
    counts = np.count_nonzero(valid, axis=1)
    work = np.where(valid, values, np.inf)
    work.sort(axis=1)
    rows = np.arange(len(work))
    lower = work[rows, (counts-1)//2]
    upper = work[rows, counts//2]
    # Both terms and the division stay in the original float32 dtype, just as
    # NumPy's median mean of the central one/two entries. Inputs here are finite
    # gray values, offsets or residuals; invalid positions are excluded by valid.
    return (lower+upper)/2.


def _finite_median(values):
    """Exact finite float32 segment median used after observed edge validation."""
    size = len(values)
    middle = size//2
    work = values.copy()
    work.partition((middle-1, middle) if size % 2 == 0 else middle)
    return float((work[middle-1]+work[middle])/np.float32(2.)) if size % 2 == 0 else float(work[middle])


def _profile_centres(shared, prior, centers, normal, *, radius, min_contrast, normal_step):
    """Use local flanking background and interpolated threshold crossings."""
    if len(centers) == 0:
        return [], dict(profiles_attempted=0, profile_candidates=0)
    expected = np.clip(prior.widths_at(centers), 1., 64.)
    extent = float(radius + np.max(expected) + 6.)
    offsets = np.arange(-extent, extent + .25 * normal_step, normal_step, dtype=np.float32)
    points = centers[:, None, :] + offsets[None, :, None] * normal
    mx, my = points[..., 0].astype(np.float32), points[..., 1].astype(np.float32)
    height, width = shared.gray.shape
    valid = (mx >= 0) & (mx <= width-1) & (my >= 0) & (my <= height-1)
    profiles = cv2.remap(shared.gray, mx, my, cv2.INTER_LINEAR).astype(np.float32)
    if shared.blocked is not None:
        blocked = cv2.remap(shared.blocked, mx, my, cv2.INTER_LINEAR)
        valid &= blocked == 0
    records = []
    rejections = dict(background=0, contrast=0, candidate=0, ambiguous=0)
    boundary = radius + .5*expected[:, None] + 1.
    left = valid & (offsets[None, :] < -boundary)
    right = valid & (offsets[None, :] > boundary)
    background_ok = (np.count_nonzero(left, axis=1) >= 3) & (np.count_nonzero(right, axis=1) >= 3)
    rejections['background'] = int(np.count_nonzero(~background_ok))
    rows = np.flatnonzero(background_ok)
    if not len(rows):
        return records, dict(profiles_attempted=len(centers), profile_candidates=0,
                             profile_rejections=rejections)
    left, right = left[rows], right[rows]
    row_profiles, row_valid = profiles[rows], valid[rows]
    left_level = _masked_row_median(row_profiles, left)
    right_level = _masked_row_median(row_profiles, right)
    left_x = _masked_row_median(offsets[None, :], left)
    right_x = _masked_row_median(offsets[None, :], right)
    background = left_level[:, None] + ((offsets[None, :]-left_x[:, None]) *
        (right_level-left_level)[:, None] / (right_x-left_x)[:, None])
    signals = row_profiles-background
    sides = left | right
    side_median = _masked_row_median(signals, sides)
    mad = _masked_row_median(np.abs(signals-side_median[:, None]), sides)
    # Keep the original scalar promotion here: NumPy scalar * Python float
    # differs from array multiplication on some supported NumPy versions.
    noises = np.array([max(2., float(1.4826*value)) for value in mad])
    central = row_valid & (np.abs(offsets)[None, :] < radius+expected[rows, None])
    central_count = np.count_nonzero(central, axis=1)
    largest = np.partition(np.where(central, signals, -np.inf), -3, axis=1)[:, -3:]
    peaks = np.median(largest, axis=1).astype(np.float64)
    contrast_gates = np.maximum(min_contrast, 2.*noises)
    contrast_ok = (central_count >= 3) & (peaks >= contrast_gates)
    rejections['contrast'] = int(np.count_nonzero(~contrast_ok))
    thresholds = np.maximum(4.2, .48*peaks)
    # Scalar threshold comparisons in the original loop cast to signal dtype.
    on = (signals > thresholds.astype(signals.dtype)[:, None]) & row_valid
    transitions = np.diff(np.pad(on, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    offsets_interp = offsets.astype(np.float64)
    valid_interp = row_valid.astype(np.float64)
    profiles_interp = row_profiles.astype(np.float64)
    prior_direction = prior.direction
    for row in np.flatnonzero(contrast_ok):
        index = rows[row]
        profile, signal = row_profiles[row], signals[row]
        noise, contrast_gate, threshold = float(noises[row]), float(contrast_gates[row]), float(thresholds[row])
        choices = []
        for start, stop in zip(np.flatnonzero(transitions[row] == 1), np.flatnonzero(transitions[row] == -1)):
            if (start == 0 or stop == len(offsets) or stop-start < 2
                    or not valid[index, start-1] or not valid[index, stop]):
                continue
            edge_left = offsets[start-1] + normal_step*np.clip(
                (threshold-signal[start-1])/max(1e-5, signal[start]-signal[start-1]), 0, 1)
            edge_right = offsets[stop-1] + normal_step*np.clip(
                (signal[stop-1]-threshold)/max(1e-5, signal[stop-1]-signal[stop]), 0, 1)
            apparent_width = float(edge_right-edge_left)
            shift = float((edge_left+edge_right)*.5)
            contrast = _finite_median(signal[start:stop])
            if (abs(shift) > radius or not .75 <= apparent_width <= min(64., 6.*expected[index]+2.)
                    or contrast < contrast_gate):
                continue
            # A slope between unlike flanking backgrounds can manufacture a
            # closed residual bump around a single brightness step. Require
            # both raw-image edge polarities as well as residual crossings.
            probes = np.array([edge_left-1., edge_left+1., edge_right-1., edge_right+1.])
            if np.any(np.interp(probes, offsets_interp, valid_interp[row]) < 1.-1e-6):
                continue
            edge_values = np.interp(probes, offsets_interp, profiles_interp[row])
            if min(edge_values[1]-edge_values[0], edge_values[2]-edge_values[3]) < 3.:
                continue
            quality = contrast/(contrast+2.*noise+5.)
            score = quality - .4*abs(shift)/radius - .1*abs(math.log(apparent_width/expected[index]))
            choices.append((score, shift, quality))
        if not choices:
            rejections['candidate'] += 1
            continue
        choices.sort(reverse=True)
        if (len(choices) > 1 and choices[0][0]-choices[1][0] < .08
                and abs(choices[0][1]-choices[1][1]) > max(2., .5*expected[index])):
            rejections['ambiguous'] += 1
            continue
        _, shift, quality = choices[0]
        point = centers[index] + shift*normal
        records.append(dict(point=point, quality=float(quality), profile_shift_px=shift,
                            along=float((point-prior.p0)@prior_direction)))
    return records, dict(profiles_attempted=len(centers), profile_candidates=len(records),
                         profile_rejections=rejections)


def _fit_profiles(prior, records, visible, diagnostics, *, sample_spacing, tile_length,
                  max_tile_weight, robust_inlier, search_radius, max_angle, min_support, min_span):
    samples = np.array([item['point'] for item in records], np.float64).reshape(-1, 2)
    weights = np.array([item['quality'] for item in records], np.float64)
    def failed(reason, support=0., residual=None):
        diagnostics['reason'] = reason
        return BlockLineObservation(None, 0., float(support), residual, samples.copy(), weights.copy(), [], diagnostics)
    if len(records) < 6:
        return failed('insufficient_profile_centres')
    along = (samples-prior.p0)@prior.direction
    lower, upper = (visible-prior.p0)@prior.direction
    length = float(upper-lower)
    block_ids = np.floor((along-lower)/tile_length).astype(int)
    for block in np.unique(block_ids):
        selected = block_ids == block
        weights[selected] *= min(1., max_tile_weight/float(weights[selected].sum()))
    mark = perf_counter()
    try:
        center, direction, weights, inliers, seed_count = _robust_weighted_svd(
            samples, weights, block_ids, robust_inlier)
    except (ValueError, np.linalg.LinAlgError):
        return failed('insufficient_profile_svd_support')
    finally:
        diagnostics['timings_ms']['svd'] = (perf_counter()-mark)*1000.
    if direction@prior.direction < 0:
        direction = -direction
    normal = np.array([-direction[1], direction[0]])
    angle = math.degrees(math.acos(float(np.clip(direction@prior.direction, -1., 1.))))
    span = float(np.ptp(along[inliers]))
    support = min(1., np.count_nonzero(inliers)*sample_spacing/max(1., length))
    diagnostics.update(seed_inlier_samples=seed_count, inlier_samples=int(np.count_nonzero(inliers)),
        support_span_px=span, observed_angle_delta_deg=angle,
        tile_weight_sums={str(int(block)): float(weights[block_ids == block].sum())
                          for block in np.unique(block_ids)})
    if angle > max_angle or span < min_span or support < min_support:
        return failed('insufficient_profile_coverage', support)
    denominator = float(prior.normal@normal)
    visible_offsets = ((center-visible)@normal)/denominator
    if np.max(np.abs(visible_offsets)) > search_radius:
        return failed('profile_visible_offset_outside_search', support)
    endpoints = np.stack((prior.p0, prior.p1))
    offsets = ((center-endpoints)@normal)/denominator
    geometry = LineGeometry(*(endpoints+offsets[:, None]*prior.normal), prior.width0, prior.width1)
    errors = (samples[inliers]-center)@normal
    rms = float(np.sqrt(np.average(errors**2, weights=weights[inliers])))
    quality = float(np.mean([record['quality'] for record, keep in zip(records, inliers) if keep]))
    confidence = quality*math.sqrt(min(1., span/max(1., length)))*min(1., support/.5)*math.exp(-rms/2.)
    if confidence < .15:
        return failed('low_profile_observation_confidence', support, rms)
    diagnostics.update(reason='profile_centres_weighted_svd',
        visible_parent_anchors=visible.tolist(), visible_anchor_normal_offsets_px=visible_offsets.tolist(),
        endpoint_normal_offsets_px=offsets.tolist(),
        uncertainty=line_observation_uncertainty(prior, geometry, samples, weights, block_ids, visible))
    return BlockLineObservation(geometry, float(confidence), support, rms,
                                samples.copy(), weights.copy(), [], diagnostics)


def observe_profile_line(frame_bgr, prior, *, prepared=None, occlusion_mask=None, gray_image=None,
                         search_radius_px=16., sample_spacing_px=8., tile_length_px=160,
                         normal_step_px=.5, min_contrast=7., max_angle_deg=8., min_support=.2,
                         min_sample_span_px=32., max_tile_weight=1., robust_inlier_px=2., max_profiles=64):
    """Profile-only centre observation; no LSD and no pixel width measurements.

    At most ``max_profiles`` locations span the visible segment. ``support`` is
    the fraction of planned sampling coverage supported by robust inliers, not
    the fraction of full-frame paint pixels. Returned widths always equal prior.
    """
    started = perf_counter()
    shared = resolve_observation_frame(frame_bgr, prepared, occlusion_mask=occlusion_mask, gray_image=gray_image)
    prior = _validate(prior, (search_radius_px, sample_spacing_px, tile_length_px, min_contrast,
        max_angle_deg, min_support, min_sample_span_px, max_tile_weight, robust_inlier_px), normal_step_px)
    if max_angle_deg >= 45 or min_support > 1 or sample_spacing_px < 1 or search_radius_px > 128:
        raise ValueError('Invalid profile angle/support/sampling/search configuration')
    if isinstance(max_profiles, bool) or not isinstance(max_profiles, (int, np.integer)) or max_profiles < 6:
        raise ValueError('max_profiles must be an integer >=6')
    diagnostics = dict(method='profile_only_weighted_svd', lsd_segments=0,
        image_width_updates_geometry=False, width_observations_source='none', shared_preparation=prepared is not None,
        uncertainty=dict(available=False, calibrated=False, reason='no_accepted_geometry'),
        timings_ms=dict(preparation=(perf_counter()-started)*1000., profile=0., lsd=0., svd=0.))
    visible = _visible(prior, frame_bgr.shape, search_radius_px)
    if visible is None or np.linalg.norm(visible[1]-visible[0]) < min_sample_span_px:
        diagnostics.update(reason='insufficient_visible_parent_length')
        result = BlockLineObservation(None, 0., 0., None, np.empty((0, 2)), np.empty(0), [], diagnostics)
    else:
        lower, upper = (visible-prior.p0)@prior.direction
        along = np.arange(lower+2., upper-1., sample_spacing_px)
        if len(along) > max_profiles:
            along = np.linspace(along[0], along[-1], max_profiles)
        effective_spacing = max(sample_spacing_px, float(upper-lower)/max(1, len(along)))
        centers = prior.p0+along[:, None]*prior.direction
        mark = perf_counter()
        records, details = _profile_centres(shared, prior, centers, prior.normal,
            radius=search_radius_px, min_contrast=min_contrast, normal_step=normal_step_px)
        diagnostics['timings_ms']['profile'] = (perf_counter()-mark)*1000.
        diagnostics.update(details)
        diagnostics['profile_sampling_spacing_px'] = effective_spacing
        result = _fit_profiles(prior, records, visible, diagnostics, sample_spacing=effective_spacing,
            tile_length=tile_length_px, max_tile_weight=max_tile_weight, robust_inlier=robust_inlier_px,
            search_radius=search_radius_px, max_angle=max_angle_deg, min_support=min_support,
            min_span=min_sample_span_px)
    result.diagnostics['timings_ms']['total'] = (perf_counter()-started)*1000.
    return result


def observe_lsd_profile_line(frame_bgr, prior, *, prepared=None, occlusion_mask=None, gray_image=None,
                             refine_radius_px=3., normal_step_px=.5, profile_min_contrast=7.,
                             min_refined_fraction=.5, max_profiles=64, **lsd_options):
    """Refine existing LSD centres; insufficient refinement explicitly keeps LSD.

    A failed LSD fit is never upgraded to success using profiles alone. Returned
    width_samples come exclusively from the original LSD paired-edge evidence.
    """
    started = perf_counter()
    shared = resolve_observation_frame(frame_bgr, prepared, occlusion_mask=occlusion_mask, gray_image=gray_image)
    prior = _validate(prior, (refine_radius_px, profile_min_contrast, min_refined_fraction), normal_step_px)
    if min_refined_fraction > 1 or refine_radius_px > 16:
        raise ValueError('Invalid profile refinement radius or minimum coverage')
    if isinstance(max_profiles, bool) or not isinstance(max_profiles, (int, np.integer)) or max_profiles < 6:
        raise ValueError('max_profiles must be an integer >=6')
    preparation = (perf_counter()-started)*1000.
    mark = perf_counter()
    base = observe_full_line(frame_bgr, prior, prepared=shared, **lsd_options)
    lsd_total = (perf_counter()-mark)*1000.
    timings = dict(preparation=preparation, lsd=base.diagnostics['timings_ms']['lsd'],
                   lsd_total=lsd_total, profile=0., svd=0.)
    def fallback(reason, details=None):
        diagnostic = copy.deepcopy(base.diagnostics)
        diagnostic.update(method='lsd_profile_weighted_svd', refinement_used=False,
            refinement_reason=reason, width_observations_source='original_lsd_double_edges')
        if details:
            diagnostic['refinement'] = details
        diagnostic['timings_ms'] = {**timings, 'total': (perf_counter()-started)*1000.}
        return BlockLineObservation(base.geometry, base.confidence, base.support, base.residual_px,
            base.samples.copy(), base.weights.copy(), copy.deepcopy(base.width_samples), diagnostic)
    if base.geometry is None:
        return fallback('lsd_observation_failed')
    selected = base.weights > 0
    centers = base.samples[selected]
    original_sample_count = len(centers)
    if len(centers) > max_profiles:
        centers = centers[np.rint(np.linspace(0, len(centers)-1, max_profiles)).astype(int)]
    mark = perf_counter()
    records, details = _profile_centres(shared, prior, centers, base.geometry.normal,
        radius=refine_radius_px, min_contrast=profile_min_contrast, normal_step=normal_step_px)
    timings['profile'] = (perf_counter()-mark)*1000.
    if len(records) < max(6, math.ceil(min_refined_fraction*len(centers))):
        return fallback('insufficient_profile_refinement_support', details)
    search_radius = lsd_options.get('search_radius_px', 16.)
    visible = _visible(prior, frame_bgr.shape, search_radius)
    diagnostic = copy.deepcopy(base.diagnostics)
    diagnostic.update(method='lsd_profile_weighted_svd', refinement_used=True, refinement=details,
        width_observations_source='original_lsd_double_edges', timings_ms=timings)
    effective_spacing = lsd_options.get('sample_spacing_px', 8.)*original_sample_count/len(centers)
    diagnostic['profile_sampling_spacing_px'] = effective_spacing
    result = _fit_profiles(prior, records, visible, diagnostic,
        sample_spacing=effective_spacing, tile_length=lsd_options.get('tile_length_px', 160),
        max_tile_weight=lsd_options.get('max_tile_weight', 1.), robust_inlier=lsd_options.get('robust_inlier_px', 2.),
        search_radius=search_radius, max_angle=lsd_options.get('max_angle_deg', 8.),
        min_support=lsd_options.get('min_support', .15), min_span=lsd_options.get('min_sample_span_px', 32.))
    if result.geometry is None:
        return fallback(result.diagnostics['reason'], details)
    normal = base.geometry.normal
    correction = np.abs(((result.geometry.p0-visible)@result.geometry.normal) /
        float(normal@result.geometry.normal) - ((base.geometry.p0-visible)@normal))
    if np.max(correction) > refine_radius_px:
        return fallback('refined_line_extrapolation_outside_local_search', details)
    result.width_samples = copy.deepcopy(base.width_samples)
    result.diagnostics['timings_ms']['total'] = (perf_counter()-started)*1000.
    return result
