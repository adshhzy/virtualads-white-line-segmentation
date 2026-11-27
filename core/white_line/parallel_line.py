"""Frame-local observation from projection-guided CUDA profiles."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from .block_lsd import BlockLineObservation
from .observation_preprocessing import LocalObservationFrame, prepare_local_observation_frame
from .observations import LineGeometry
from .projected_regions import _clip_xy, _clip_segment

MAX_PROFILES = 160
_BLUR_PROBE_PX = 5.
PLAN_DTYPE = np.dtype([('parameters', '<f4', 12), ('profiles', '<i4')])

_STATUS = ('parallel_profile_consensus', 'insufficient_parallel_support',
           'ambiguous_parallel_hypotheses', 'parallel_fit_outside_search', 'ill_conditioned_parallel_fit')


def _parameters(prior, shape, radius, spacing, span, width_limit, optical_blur_px=0.):
    height, width = shape[:2]
    x, y = prior.p0.tolist()
    ex, ey = prior.p1.tolist()
    dx, dy = ex - x, ey - y
    interval = _clip_xy(x, y, dx, dy, -radius, -radius, width-1+radius, height-1+radius)
    if interval is None:
        return None, 'parent_out_of_frame'
    first, last = interval
    x0, y0 = x + first*dx, y + first*dy
    x1, y1 = x + last*dx, y + last*dy
    ax, ay = x1-x0, y1-y0
    length = math.hypot(ax, ay)
    if length < span:
        return None, 'insufficient_visible_parent_length'
    visible = np.array(((x0, y0), (x1, y1)))
    direction = np.array((ax/length, ay/length))
    if type(prior) is LineGeometry:
        width_delta = prior.width1 - prior.width0
        widths = [min(4096., max(.5, prior.width0 + t * width_delta)) for t in interval]
    else:
        widths = prior.widths_at(visible)
    if optical_blur_px:
        widths = np.hypot(widths, optical_blur_px)
    widths = np.minimum(widths, width_limit)
    profiles = min(MAX_PROFILES, max(8, 1+math.ceil(length/spacing)))
    return (visible, direction, length, widths, profiles), None


def _upload_region(frame, context, active, radius):
    # Only the support rectangle is staged; all clipping and mask tests inside it run on CUDA.
    left = top = math.inf
    right = bottom = -math.inf
    widest = 0.
    for _, (visible, _, _, widths, _) in active:
        (ax, ay), (bx, by) = visible.tolist()
        left, top = min(left, ax, bx), min(top, ay, by)
        right, bottom = max(right, ax, bx), max(bottom, ay, by)
        widest = max(widest, widths[0], widths[1])
    margin = math.ceil(radius + widest + 6.)
    x0, y0 = max(0, math.floor(left)-margin), max(0, math.floor(top)-margin)
    x1 = min(frame.shape[1], math.ceil(right)+margin+1)
    y1 = min(frame.shape[0], math.ceil(bottom)+margin+1)
    image = frame[y0:y1, x0:x1]
    mask = context.occlusion_mask
    return image, (None if mask is None else mask[y0:y1, x0:x1]), np.array([x0, y0])


def _end_support(anchors, flags, visible):
    """Count end-third inliers and detect extrapolation beyond all measured support."""
    axis = anchors[1] - anchors[0]
    first, last = (visible - anchors[0]) @ axis * ((len(flags)-1) / (axis @ axis))
    third = (last-first)/3.
    inliers = np.flatnonzero(flags)
    counts, extrapolated = [], []
    for a, b, towards_start in ((first, first+third, first <= last), (last-third, last, last < first)):
        low, high = sorted((a, b))
        start, stop = max(0, math.ceil(low-1e-6)), max(0, math.floor(high+1e-6)+1)
        counts.append(int(np.count_nonzero(flags[start:stop])))
        extrapolated.append(not len(inliers) or bool(inliers[0] >= stop if towards_start else inliers[-1] < start))
    return counts, extrapolated


def _observation(prior, info, values, reason, timing, compute_uncertainty, backend, target, shape,
                 visible_target=None):
    diagnostics = dict(method='parallel_line', lsd_backend=backend, reason=reason,
        timings_ms=timing, image_width_updates_geometry=False, supplied_prior_is_not_evidence=True)
    geometry, confidence, support, rms = None, 0., 0., None
    if values is not None:
        left, right, score, support, residual, span, inliers, status, v0, covariance, v1, merit = map(float, values[:12])
        if len(values) > 12:
            diagnostics['middle_inliers'] = int(values[12])
        status = int(status)
        diagnostics.update(reason=_STATUS[status], profiles=info[4], inlier_samples=int(inliers),
                           support_span_px=span, vote_score=merit)
        if status == 0:
            visible, direction, length, _, _ = info
            if len(values) > 13 and target is not None:
                on_screen = visible_target
                if on_screen is None:
                    on_screen = _clip_segment(np.asarray(target), 0, 0, shape[1]-1, shape[0]-1)
                if on_screen is not None:
                    counts, extrapolated = _end_support(visible, values[13:13+info[4]], on_screen)
                    diagnostics.update(target_end_inliers=counts, target_end_extrapolated=extrapolated)
            normal = np.array([-direction[1], direction[0]])
            anchors = np.array((prior.p0, prior.p1))
            offsets = left + ((anchors-visible[0]) @ direction) * ((right-left)/length)
            endpoints = anchors + offsets[:, None]*normal
            geometry = LineGeometry(*endpoints, prior.width0, prior.width1)
            confidence, rms = score, residual
            diagnostics.update(visible_parent_anchors=visible.tolist(),
                               visible_anchor_normal_offsets_px=[left, right],
                               observed_angle_delta_deg=abs(math.degrees(math.atan2(right-left, length))))
            if compute_uncertainty:
                diagnostics['uncertainty'] = dict(available=True, calibrated=False,
                    model='profile_consensus_residuals', coordinate='prior_normal_offsets',
                    visible_anchors=visible.tolist(), anchor_covariance_px2=[[v0, covariance], [covariance, v1]],
                    residual_rms_px=rms)
    return BlockLineObservation(geometry, confidence, support, rms, np.empty((0, 2)), np.empty(0),
                                diagnostics=diagnostics)


def observe_parallel_parents(frame, priors, *, prepared=None, search_radius_px=16., max_angle_deg=8.,
                             min_contrast=6., min_sample_span_px=32., min_support=.15,
                             sample_spacing_px=6., max_pair_width_px=64., compute_uncertainty=True,
                             lsd_backend='cuda_parallel', _target_retry=False, _optical_blur_px=0.,
                             _support_targets=None, _retry_children=None, _retry_blurred=False, **_lsd_options):
    """Estimate parent location/direction and return one observation per supplied slot."""
    started = perf_counter()
    if lsd_backend == 'torch_parallel':
        from ._torch_parallel import get_detector
    elif lsd_backend == 'cuda_parallel':
        from ._optional import optional_module
        get_detector = optional_module('_cuda_parallel').get_detector
    else:
        raise ValueError('Expected a parallel line observation backend')
    context = prepare_local_observation_frame(frame) if prepared is None else prepared
    if not isinstance(context, LocalObservationFrame) or context.source_frame is not frame:
        raise ValueError('CUDA parallel observation expects a local context for this exact frame')
    scales = (search_radius_px, max_angle_deg, min_contrast, min_sample_span_px,
              min_support, sample_spacing_px, max_pair_width_px)
    if any(not math.isfinite(value) or value <= 0 for value in scales) or max_angle_deg >= 45 or min_support > 1:
        raise ValueError('Invalid parallel line search/contrast/support configuration')
    slope = math.tan(math.radians(max_angle_deg))
    def parameters(prior, blur):
        return _parameters(prior, frame.shape, search_radius_px, sample_spacing_px,
                           min_sample_span_px, max_pair_width_px, blur)

    all_priors = list(priors)
    targets = [None] * len(priors) if _support_targets is None else list(_support_targets)
    items = [parameters(prior, _optical_blur_px) if prior is not None else (None, None) for prior in priors]
    reviews, slots, clipped_targets = {}, {}, {}
    if _retry_children is not None:
        for i, (parent, child) in enumerate(zip(priors, _retry_children)):
            if parent is None or child.bbox is None:
                continue
            job, same = _review_job(i, parent, child, frame.shape, 2. * min_sample_span_px)
            reviews[i] = job, same
            if job is None:
                continue
            if targets[i] is child.endpoints:
                clipped_targets[i] = job[2]
            nominal = items[i] if same else parameters(job[1], 0.)
            blur_widths = (0., _BLUR_PROBE_PX) if _retry_blurred else (0.,)
            for blur in blur_widths:
                if same and not blur:
                    continue  # The parent already supplies this nominal fit.
                slots[i, blur] = len(items)
                clipped_targets[len(items)] = job[2]
                all_priors.append(job[1])
                targets.append(job[2])
                info, reason = nominal
                if blur and info is not None:
                    visible, direction, length, widths, profiles = info
                    widths = np.minimum(np.hypot(widths, blur), max_pair_width_px)
                    info = visible, direction, length, widths, profiles
                items.append((info, reason))
    active = [(index, info) for index, (info, _) in enumerate(items) if info is not None]
    detections = {}
    preparation, elapsed = 0., 0.
    if active:
        image, mask, origin = _upload_region(frame, context, active, search_radius_px)
        plans = np.empty(len(active), dtype=PLAN_DTYPE)
        for plan, (_, (visible, direction, length, widths, profiles)) in zip(plans, active):
            plan['parameters'] = (*(visible[0]-origin), *direction, length, *widths, search_radius_px,
                                  slope, min_contrast, min_sample_span_px, min_support)
            plan['profiles'] = profiles
        preparation = (perf_counter()-started)*1000.
        began = perf_counter()
        detector = get_detector()
        if slots:
            values = detector.detect(image, mask, plans, include_profile_support=True, merge_reviews=True)
        elif _support_targets is not None:
            values = detector.detect(image, mask, plans, include_profile_support=True)
        elif _target_retry:
            values = detector.detect(image, mask, plans, include_middle_support=True)
        else:
            values = detector.detect(image, mask, plans)
        elapsed = (perf_counter()-began)*1000.
        detections = {index: result for (index, _), result in zip(active, values)}
    # Attribute the shared observation time to the requested lines, including
    # speculative candidates that the acceptance checks never need to decode.
    fraction = 1./max(1, sum(info is not None for info, _ in items[:len(priors)]))
    def read(index):
        prior, (info, reason) = all_priors[index], items[index]
        return None if prior is None else _observation(prior, info, detections.get(index), reason,
            dict(gpu_parallel=elapsed*fraction if info is not None else 0.,
                 preparation=preparation*fraction if info is not None else 0.), compute_uncertainty,
            lsd_backend, targets[index], frame.shape, clipped_targets.get(index))

    observations = [read(i) for i in range(len(priors))]
    if _retry_children is not None:
        retry_rejected_segments(frame, priors, observations, _retry_children, prepared=context,
            options=dict(min_sample_span_px=min_sample_span_px), retry_blurred=_retry_blurred,
            planned=reviews, read_review=lambda i, blur: read(slots[i, blur]))
    return observations


def _target_rejection(local, required_span, blur_extent):
    if local.geometry is None:
        return local.diagnostics['reason']
    if local.diagnostics['support_span_px'] < required_span:
        return 'insufficient_target_support_span'
    if local.diagnostics['middle_inliers'] < 2:
        return 'insufficient_middle_target_support'
    if blur_extent:
        if 2 * local.diagnostics['inlier_samples'] < local.diagnostics['profiles']:
            return 'insufficient_blurred_target_support'
        # A short fragment at the frame edge cannot corroborate a weak ridge's
        # direction over the requested segment.
        if local.diagnostics['support_span_px'] < blur_extent:
            return 'insufficient_blurred_target_extent'
    return None


def _edge_translation(local, target, visible):
    """A short edge fragment may verify a translation without extrapolating its rotation."""
    visible_length = math.hypot(*(visible[1] - visible[0]))
    if (local.diagnostics['support_span_px'] < .85 * visible_length or
            min(local.diagnostics['target_end_inliers']) < 2):
        return None
    normal = target.normal
    fitted_normal = local.geometry.normal
    offsets = (local.geometry.p0 - visible) @ fitted_normal / (normal @ fitted_normal)
    half0, half1 = .5 * target.widths_at(visible)
    offset0, offset1 = offsets
    # Moving both ends requires the measured ridge to leave the original
    # band on the same side at both ends of the on-screen interval.
    if not ((offset0 > half0 and offset1 > half1) or (offset0 < -half0 and offset1 < -half1)):
        return None
    limit = min(half0, half1)
    if (abs(offset0) > math.hypot(half0, .5 * _BLUR_PROBE_PX) or
            abs(offset1) > math.hypot(half1, .5 * _BLUR_PROBE_PX) or .5 * abs(offset1-offset0) > limit):
        return None
    # Both estimates remain plausible on a blurred fragment. Move toward the
    # observed ridge while retaining the projected centre throughout the visible strip.
    return float(max(-limit, min(limit, .5 * (offset0 + offset1))))


def _review_job(i, parent, child, shape, min_span):
    same = (child.endpoints[0, 0] == parent.p0[0] and
            np.array_equal(child.endpoints, (parent.p0, parent.p1)) and
            child.widths[0] == parent.width0 and child.widths[1] == parent.width1)
    visible = _clip_segment(child.endpoints, 0, 0, shape[1]-1, shape[0]-1)
    length = 0. if visible is None else math.hypot(*(visible[1]-visible[0]))
    if length < min_span:
        return None, same
    return (i, LineGeometry(*child.endpoints, *child.widths), visible, max(min_span, .5 * length)), same


def retry_rejected_segments(frame, priors, observations, children, *, prepared, options, retry_blurred=False,
                            planned=None, read_review=None):
    """Verify unsupported target ends and recover rejected parents on the visible target."""
    nominal, blurred = [], []
    min_span = 2. * options.get('min_sample_span_px', 32.)
    for i, (parent, observed, child) in enumerate(zip(priors, observations, children)):
        if observed is None or child.bbox is None:
            continue
        if observed.geometry is not None:
            extrapolated = observed.diagnostics.get('target_end_extrapolated', ())
            if sum(extrapolated) != 1 or observed.diagnostics['target_end_inliers'][extrapolated.index(False)] < 2:
                continue
        job, same_as_parent = (planned[i] if planned is not None else
                               _review_job(i, parent, child, frame.shape, min_span))
        if same_as_parent and not (retry_blurred and observed.diagnostics['reason'] == _STATUS[1]):
            continue
        if job is None:
            if observed.geometry is None:
                observed.diagnostics['target_retry_reason'] = 'insufficient_visible_target_length'
            continue
        queue = blurred if same_as_parent else nominal
        queue.append(job)
    for jobs, blur_px in ((nominal, 0.), (blurred, _BLUR_PROBE_PX)):
        if not jobs:
            continue
        fits = ([read_review(job[0], blur_px) for job in jobs] if read_review is not None else
                observe_parallel_parents(frame, [job[1] for job in jobs], prepared=prepared,
                    _target_retry=True, _optical_blur_px=blur_px, _support_targets=[job[2] for job in jobs], **options))
        for job, local in zip(jobs, fits):
            i, target, visible, required_span = job
            primary = observations[i]
            reason = _target_rejection(local, required_span, .5 * target.length if blur_px else 0.)
            if reason == 'insufficient_blurred_target_extent':
                shift = _edge_translation(local, target, visible)
                if shift is not None:
                    local.diagnostics.update(visible_translation_only=True, visible_translation_px=shift)
                    reason = None
            if primary.geometry is not None:
                # Only replace a valid parent when the local fit covers both ends
                # and the two models would protect different paint at the unsupported end.
                if reason or min(local.diagnostics['target_end_inliers']) < 2:
                    continue
                missing = np.asarray(primary.diagnostics['target_end_extrapolated'])
                normal = target.normal
                parent_normal, local_normal = primary.geometry.normal, local.geometry.normal
                parent_offset = ((primary.geometry.p0 - visible) @ parent_normal) / (parent_normal @ normal)
                local_offset = ((local.geometry.p0 - visible) @ local_normal) / (local_normal @ normal)
                differs = np.abs(parent_offset-local_offset) > .5*target.widths_at(visible)
                if not np.array_equal(differs, missing):
                    continue
            if reason:
                key = 'blur_retry_reason' if blur_px else 'target_retry_reason'
                primary.diagnostics[key] = reason
                if retry_blurred and not blur_px and reason == _STATUS[1]:
                    blurred.append(job)
                continue
            parent_reason = 'unsupported_target_end' if primary.geometry is not None else primary.diagnostics['reason']
            local.diagnostics.update(parent_rejection_reason=parent_reason,
                                     observation_scope='target_retry')
            if blur_px:
                local.diagnostics.update(optical_blur_px=blur_px, target_retry_reason=_STATUS[1])
            observations[i] = local
