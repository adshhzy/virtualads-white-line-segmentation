"""Frame-local observation from projection-guided CUDA profiles."""
from __future__ import annotations

import math
from time import perf_counter

import numpy as np

from .block_lsd import BlockLineObservation
from .observation_preprocessing import LocalObservationFrame, prepare_local_observation_frame
from .observations import LineGeometry
from .projected_regions import _clip_segment

MAX_PROFILES = 160
PLAN_DTYPE = np.dtype([('parameters', '<f4', 12), ('profiles', '<i4')])

_STATUS = ('parallel_profile_consensus', 'insufficient_parallel_support',
           'ambiguous_parallel_hypotheses', 'parallel_fit_outside_search', 'ill_conditioned_parallel_fit')


def _parameters(prior, shape, radius, spacing, span, width_limit):
    height, width = shape[:2]
    visible = _clip_segment(np.stack((prior.p0, prior.p1)), -radius, -radius,
                            width-1+radius, height-1+radius)
    if visible is None:
        return None, 'parent_out_of_frame'
    length = math.hypot(*(visible[1]-visible[0]))
    if length < span:
        return None, 'insufficient_visible_parent_length'
    direction = (visible[1]-visible[0]) / length
    widths = np.minimum(prior.widths_at(visible), width_limit)
    profiles = min(MAX_PROFILES, max(8, 1+math.ceil(length/spacing)))
    return (visible, direction, length, widths, profiles), None


def _upload_region(frame, context, active, radius):
    # Only the support rectangle is staged; all clipping and mask tests inside it run on CUDA.
    margin = math.ceil(radius + max(float(max(row[3])) for _, row in active) + 6.)
    anchors = np.concatenate([row[0] for _, row in active])
    x0, y0 = (max(0, math.floor(float(v))-margin) for v in np.min(anchors, axis=0))
    x1 = min(frame.shape[1], math.ceil(float(anchors[:, 0].max()))+margin+1)
    y1 = min(frame.shape[0], math.ceil(float(anchors[:, 1].max()))+margin+1)
    image = frame[y0:y1, x0:x1]
    mask = context.occlusion_mask
    return image, (None if mask is None else mask[y0:y1, x0:x1]), np.array([x0, y0])


def _observation(prior, info, values, reason, timing, compute_uncertainty, backend):
    diagnostics = dict(method='parallel_line', lsd_backend=backend, reason=reason,
        timings_ms=timing, image_width_updates_geometry=False, supplied_prior_is_not_evidence=True)
    geometry, confidence, support, rms = None, 0., 0., None
    if values is not None:
        left, right, score, support, residual, span, inliers, status, v0, covariance, v1, merit = map(float, values)
        status = int(status)
        diagnostics.update(reason=_STATUS[status], profiles=info[4], inlier_samples=int(inliers),
                           support_span_px=span, vote_score=merit)
        if status == 0:
            visible, direction, length, _, _ = info
            normal = np.array([-direction[1], direction[0]])
            offsets = left + ((np.stack((prior.p0, prior.p1))-visible[0]) @ direction) * ((right-left)/length)
            endpoints = np.stack((prior.p0, prior.p1)) + offsets[:, None]*normal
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
                             lsd_backend='cuda_parallel', **_lsd_options):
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
    items = [_parameters(prior, frame.shape, search_radius_px, sample_spacing_px,
                        min_sample_span_px, max_pair_width_px) if prior is not None else (None, None)
             for prior in priors]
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
        values = get_detector().detect(image, mask, plans)
        elapsed = (perf_counter()-began)*1000.
        detections = {index: result for (index, _), result in zip(active, values)}
    fraction = 1./max(1, len(active))
    return [None if prior is None else _observation(prior, info, detections.get(index), reason,
        dict(gpu_parallel=elapsed*fraction if info is not None else 0.,
             preparation=preparation*fraction if info is not None else 0.), compute_uncertainty, lsd_backend)
        for index, (prior, (info, reason)) in enumerate(zip(priors, items))]
