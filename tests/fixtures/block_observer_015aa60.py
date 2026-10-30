"""Frozen serial observer from 015aa60; no runtime git dependency."""
import math
from time import perf_counter
import cv2
import numpy as np
from white_line.observations import LineGeometry
from white_line.observation_preprocessing import resolve_observation_frame, sample_observation_tile, line_observation_uncertainty
from white_line.projected_regions import _clip_segment
from white_line.block_lsd import BlockLineObservation, _native_tile, _validate_lsd_edges, _lsd_edges, _pair_samples, _single_samples, _robust_weighted_svd, _tile_maps
SOURCE_COMMIT = '015aa608f0cfaffde53df5bddced57f6876d755f'
SOURCE_MODULE_SHA256 = '605513a8795a5b1a0d768cfb6e51cc3a6ff1dcf43b2841ad4892ac09cbe3ec8c'
SOURCE_FUNCTION_SHA256 = '783bf0a2b0358b17ab2568ff2c82ff3154e52806572a6171a94695491355d18e'

def observe_full_line(frame_bgr, prior, *, occlusion_mask=None, tile_length_px=160,
                      overlap_px=24, search_radius_px=16., max_angle_deg=8.,
                      sample_spacing_px=8., min_segment_length_px=18.,
                      min_pair_overlap_px=24., min_edge_contrast=3., min_contrast=6.,
                      max_pair_width_px=64., single_edge_max_offset_px=3.,
                      min_support=.15, min_sample_span_px=32., max_tile_weight=1.,
                      robust_inlier_px=2., gray_image=None, prepared=None, backend='auto',
                      collect_width_samples=True, compute_uncertainty=True):
    """Observe a finite full-frame parent line using actual STD-LSD edge evidence.

    ``geometry`` keeps the prior's endpoint identity and endpoint widths; only
    centre positions change. Width observations are independent image-derived
    double-edge separations, suitable for later physical-width warm-up after
    upstream calibration/quality checks. Each width sample includes the unit
    full-frame ``normal`` used for that perpendicular width measurement.
    Single-edge samples have reduced
    confidence and a tighter position gate; they never enter ``width_samples``.
    ``collect_width_samples=False`` skips width export for live position-only
    observation, without changing centre evidence, fitting or confidence.
    ``compute_uncertainty=False`` skips only covariance diagnostics; geometry,
    samples, weights, confidence, support and width evidence remain unchanged.
    ``gray_image`` optionally reuses a shared uint8 full-frame grayscale image.
    ``prepared`` shares one validated per-frame gray/occlusion snapshot across
    parent lines and is mutually exclusive with raw gray/occlusion arguments.
    The output retains the original finite parent span. Parts of that span not
    observed directly are inferred by the line fit. Position offsets are gated
    at the visible parent anchors; distant off-screen endpoints do not impose
    an artificially strict angle limit on the observed part of a long line.
    Timings expose sampling and LSD/SVD calls; total also includes their validation
    and filtering overhead, so the named timings are not an exhaustive sum.
    """
    started = perf_counter()
    if not isinstance(collect_width_samples, (bool, np.bool_)):
        raise ValueError('collect_width_samples must be boolean')
    if not isinstance(compute_uncertainty, (bool, np.bool_)):
        raise ValueError('compute_uncertainty must be boolean')
    shared = resolve_observation_frame(frame_bgr, prepared,
        occlusion_mask=occlusion_mask, gray_image=gray_image, allow_local=True)
    if backend not in ('auto', 'python', 'native'):
        raise ValueError('backend must be auto, python or native')
    native = None
    if backend != 'python':
        from white_line import _native_lsd
        status = _native_lsd.backend_status()
        if status['available']:
            native = _native_lsd
        elif backend == 'native':
            raise RuntimeError('Native LSD backend unavailable: ' + status['reason'])
    if not isinstance(prior, LineGeometry):
        raise ValueError('prior must be a full-frame LineGeometry')
    # LineGeometry fields remain mutable, so revalidate and own their values.
    prior = LineGeometry(prior.p0, prior.p1, prior.width0, prior.width1)
    if not math.isfinite(prior.length):
        raise ValueError('prior must have a finite length')
    if (not isinstance(tile_length_px, (int, np.integer)) or isinstance(tile_length_px, bool)
            or tile_length_px < 32 or not isinstance(overlap_px, (int, np.integer))
            or isinstance(overlap_px, bool) or not 0 <= overlap_px < tile_length_px - 8):
        raise ValueError('tile length/overlap must be integers with a positive useful stride')
    values = (search_radius_px, max_angle_deg, sample_spacing_px, min_segment_length_px,
              min_pair_overlap_px, min_edge_contrast, min_contrast, max_pair_width_px,
              single_edge_max_offset_px, min_support, min_sample_span_px, max_tile_weight,
              robust_inlier_px)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError('Observation scales must be finite and positive')
    if max_angle_deg >= 45 or min_support > 1 or single_edge_max_offset_px > search_radius_px:
        raise ValueError('Invalid angle, support or single-edge offset gate')
    shape = frame_bgr.shape[:2]
    diagnostics = dict(method='block_lsd_weighted_svd', lsd_refine='STD', tiles=[],
        lsd_segments=0, retained_edges=0, candidate_samples=0, deduplicated_samples=0,
        paired_samples=0, single_edge_samples=0, duplicate_samples_removed=0,
        image_width_updates_geometry=False, supplied_prior_is_not_evidence=True,
        shared_preparation=prepared is not None,
        evidence_backend='native' if native is not None else 'python',
        native_tiles=0, native_fallback_tiles=0,
        uncertainty=dict(available=False, calibrated=False,
            reason='no_accepted_geometry' if compute_uncertainty else 'not_requested'),
        timings_ms=dict(preparation=(perf_counter() - started) * 1000., sampling=0., lsd=0., svd=0.))
    if not compute_uncertainty:
        diagnostics['timings_ms']['uncertainty'] = 0.
    samples = np.empty((0, 2), np.float64)
    weights = np.empty(0, np.float64)
    def finish(reason, geometry=None, confidence=0., support=0., residual=None, widths=None):
        diagnostics['reason'] = reason
        diagnostics['timings_ms']['total'] = (perf_counter() - started) * 1000.
        return BlockLineObservation(geometry, float(confidence), float(support), residual,
                                    samples.copy(), weights.copy(), widths or [], diagnostics)
    radius = int(math.ceil(.5 * max(prior.width0, prior.width1) + search_radius_px + 6.))
    prior_length = prior.length
    prior_direction = (prior.p1-prior.p0) / prior_length
    prior_normal = np.array([-prior_direction[1], prior_direction[0]])
    basis = (prior_direction, prior_normal, prior_length)
    visible = _clip_segment(np.stack((prior.p0, prior.p1)), -search_radius_px, -search_radius_px,
                            shape[1] - 1 + search_radius_px, shape[0] - 1 + search_radius_px)
    if visible is None:
        return finish('parent_out_of_frame')
    lower, upper = (visible - prior.p0) @ prior_direction
    if upper - lower < min_sample_span_px:
        return finish('insufficient_visible_parent_length')
    length = upper - lower
    tile_span = min(float(tile_length_px), float(length))
    starts = list(np.arange(lower, upper - tile_span + 1e-6, tile_length_px - overlap_px))
    last = upper - tile_span
    if not starts or last - starts[-1] > 1.:
        starts.append(last)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    all_records = []
    normal_values = np.arange(-radius, radius + 1, dtype=np.float32)
    normal_components = normal_values[:, None] * prior_normal
    for tile_id, begin in enumerate(starts):
        mark = perf_counter()
        along_values = np.arange(begin, min(upper, begin + tile_span) + .001, dtype=np.float32)
        mx, my = _tile_maps(prior.p0, prior_direction, normal_components, along_values)
        tile, valid = sample_observation_tile(shared, mx, my)
        diagnostics['timings_ms']['sampling'] += (perf_counter() - mark) * 1000.
        native_result = None if native is None else _native_tile(native, tile, valid, detector,
            prior=prior, radius=radius, along_start=begin, tile_id=tile_id,
            sample_spacing=sample_spacing_px, search_radius=search_radius_px,
            min_contrast=min_contrast, max_pair_width=max_pair_width_px,
            min_pair_overlap=min_pair_overlap_px, min_segment_length=min_segment_length_px,
            max_angle_deg=max_angle_deg, min_edge_contrast=min_edge_contrast,
            single_edge_max_offset=single_edge_max_offset_px, bin_origin=lower, basis=basis,
            collect_width_samples=collect_width_samples)
        if native_result is not None:
            records, count, retained_edges, elapsed, contrast, reason, evidence_ms, fallback_lines = native_result
            diagnostics['timings_ms'].setdefault('native_evidence', 0.)
            diagnostics['timings_ms']['native_evidence'] += evidence_ms
            if records is None:
                # Reuse this tile's detector output: native capacity checks
                # cannot silently cause a second LSD call or drop candidates.
                edges = _validate_lsd_edges(tile, valid, fallback_lines,
                    angle_tangent=math.tan(math.radians(max_angle_deg)), min_length=min_segment_length_px,
                    min_edge_contrast=min_edge_contrast, sample_spacing=sample_spacing_px)
                retained_edges = len(edges)
                reason = 'ok' if edges else 'no_valid_edges'
                diagnostics['native_fallback_tiles'] += 1
                native_result = None
            else:
                diagnostics['native_tiles'] += 1
        else:
            if native is not None:
                diagnostics['native_fallback_tiles'] += 1
            edges, count, elapsed, contrast, reason = _lsd_edges(tile, valid, detector,
                angle_tangent=math.tan(math.radians(max_angle_deg)), min_length=min_segment_length_px,
                min_edge_contrast=min_edge_contrast, sample_spacing=sample_spacing_px)
            retained_edges = len(edges)
        diagnostics['lsd_segments'] += count
        diagnostics['retained_edges'] += retained_edges
        diagnostics['timings_ms']['lsd'] += elapsed
        mark = perf_counter()
        if native_result is None:
            records = []
        for first in edges if native_result is None else ():
            if first['polarity'] != 1:
                continue
            for second in edges:
                if second['polarity'] != -1:
                    continue
                records.extend(_pair_samples(tile, valid, first, second, radius=radius,
                    along_start=begin, prior=prior, tile_id=tile_id, sample_spacing=sample_spacing_px,
                    search_radius=search_radius_px, min_contrast=min_contrast,
                    max_pair_width=max_pair_width_px, min_pair_overlap=min_pair_overlap_px, basis=basis))
        # A short paired fragment must not suppress useful single-edge evidence
        # elsewhere in this tile. Prefer pairs per along-line bin, retaining the
        # existing stricter single-edge gate only for uncovered bins.
        paired_bins = ({int(math.floor((record['along'] - lower) / sample_spacing_px))
                       for record in records} if native_result is None else set())
        for edge in edges if native_result is None else ():
            singles = _single_samples(tile, valid, edge, radius=radius,
                along_start=begin, prior=prior, tile_id=tile_id, sample_spacing=sample_spacing_px,
                min_contrast=min_contrast, single_edge_max_offset=single_edge_max_offset_px, basis=basis,
                covered_bins=paired_bins, bin_origin=lower)
            records.extend(singles)
        diagnostics['timings_ms']['sampling'] += (perf_counter() - mark) * 1000.
        diagnostics['tiles'].append(dict(tile_id=tile_id, along_start_px=float(begin),
            along_end_px=float(along_values[-1]), lsd_segments=count, retained_edges=retained_edges,
            evidence_backend='native' if native_result is not None else 'python',
            tile_shape=list(tile.shape),
            lsd_called=reason not in ('insufficient_observed_pixels', 'insufficient_local_contrast'),
            candidate_samples=len(records), paired_samples=(int(np.count_nonzero(records[:, 8]))
                if isinstance(records, np.ndarray) else sum(r['paired'] for r in records)),
            local_contrast=contrast, reason=reason))
        all_records.append((tile_id, records))
    candidate_count = sum(len(records) for _, records in all_records)
    diagnostics['candidate_samples'] = candidate_count
    # One observation per along-line bin. Overlapping tiles, both detections of
    # the same edge and dense LSD fragments cannot vote repeatedly for a point.
    unique = {}
    compact = False
    for tile_id, candidates in all_records:
        if isinstance(candidates, np.ndarray):
            compact = True
            for index in range(len(candidates)):
                # Explicit float conversions preserve the public protocol's
                # original Python-float arithmetic and strict first-wins ties.
                along = float(candidates[index, 2])
                offset = float(candidates[index, 3])
                quality = float(candidates[index, 4])
                paired = bool(candidates[index, 8])
                key = int(math.floor((along - lower) / sample_spacing_px))
                score = (paired, quality * (1. - .35 * abs(offset) / search_radius_px))
                if key not in unique or score > unique[key][0]:
                    unique[key] = score, (candidates, index, tile_id)
        else:
            for record in candidates:
                key = int(math.floor((record['along'] - lower) / sample_spacing_px))
                # The same preference must also hold across overlapping tiles.
                score = (record['paired'], record['quality'] *
                         (1. - .35 * abs(record['offset']) / search_radius_px))
                if key not in unique or score > unique[key][0]:
                    unique[key] = score, record
    records = [unique[key][1] for key in sorted(unique)]
    diagnostics['duplicate_samples_removed'] = candidate_count - len(records)
    diagnostics['deduplicated_samples'] = len(records)
    diagnostics['paired_samples'] = sum(bool(record[0][record[1], 8]) if isinstance(record, tuple)
                                         else record['paired'] for record in records)
    diagnostics['single_edge_samples'] = len(records) - diagnostics['paired_samples']
    if len(records) < 6:
        return finish('insufficient_lsd_centre_samples')
    qualities = None
    if compact:
        # Copy only surviving rows into the same contiguous fit arrays. No
        # losing candidate gets a dict or a separate two-element point array.
        samples = np.empty((len(records), 2), np.float64)
        qualities = np.empty(len(records), np.float64)
        tile_ids = np.empty(len(records), dtype=int)
        for index, record in enumerate(records):
            if isinstance(record, tuple):
                matrix, row, tile_id = record
                samples[index] = matrix[row, :2]
                qualities[index] = matrix[row, 4]
                tile_ids[index] = tile_id
            else:
                samples[index] = record['point']
                qualities[index] = record['quality']
                tile_ids[index] = record['tile_id']
        base_weights = qualities.copy()
    else:
        samples = np.stack([record['point'] for record in records])
        base_weights = np.array([record['quality'] for record in records], np.float64)
        tile_ids = np.array([record['tile_id'] for record in records])
    for tile_id in np.unique(tile_ids):
        selected = tile_ids == tile_id
        base_weights[selected] *= min(1., max_tile_weight / float(base_weights[selected].sum()))
    weights = base_weights.copy()
    mark = perf_counter()
    try:
        # An erroneous block near an endpoint has high leverage in a global
        # least-squares initial fit. Select a seed by weighted consensus over
        # all deduplicated samples before IRLS. Every candidate is still fitted
        # with SVD to image-derived centres, including the global candidate.
        center, direction, weights, inliers, seed_count = _robust_weighted_svd(
            samples, base_weights, tile_ids, robust_inlier_px)
        diagnostics['seed_inlier_samples'] = seed_count
    except np.linalg.LinAlgError:
        return finish('svd_failed')
    except ValueError:
        return finish('insufficient_svd_support')
    finally:
        diagnostics['timings_ms']['svd'] = (perf_counter() - mark) * 1000.
    if direction @ prior_direction < 0:
        direction = -direction
    angle = math.degrees(math.acos(float(np.clip(direction @ prior_direction, -1., 1.))))
    span = float(np.ptp((samples[inliers] - prior.p0) @ prior_direction))
    support = min(1., np.count_nonzero(inliers) * sample_spacing_px / max(length, 1.))
    diagnostics.update(inlier_samples=int(np.count_nonzero(inliers)), support_span_px=span,
                       observed_angle_delta_deg=angle,
                       tile_weight_sums={str(int(tile)): float(weights[tile_ids == tile].sum())
                                         for tile in np.unique(tile_ids)})
    if angle > max_angle_deg or span < min_sample_span_px or support < min_support:
        return finish('insufficient_parent_line_support', support=support)
    normal = np.array([-direction[1], direction[0]])
    offsets = ((center - np.stack((prior.p0, prior.p1))) @ normal) / float(prior_normal @ normal)
    visible_offsets = ((center - visible) @ normal) / float(prior_normal @ normal)
    diagnostics['visible_parent_anchors'] = visible.tolist()
    diagnostics['visible_anchor_normal_offsets_px'] = visible_offsets.tolist()
    if np.max(np.abs(visible_offsets)) > search_radius_px:
        return finish('visible_anchor_offset_outside_search', support=support)
    endpoints = np.stack((prior.p0, prior.p1)) + offsets[:, None] * prior_normal
    geometry = LineGeometry(*endpoints, prior.width0, prior.width1)
    errors = (samples[inliers] - center) @ normal
    rms = float(np.sqrt(np.average(errors ** 2, weights=weights[inliers])))
    mean_quality = float(np.mean(qualities[inliers]) if compact else
        np.mean([record['quality'] for record, keep in zip(records, inliers) if keep]))
    confidence = mean_quality * math.sqrt(min(1., span / max(length, 1.))) * min(1., support / .5)
    confidence *= math.exp(-rms / 2.)
    if confidence < .15:
        return finish('low_observation_confidence', support=support, residual=rms)
    width_samples = ([dict(position=record['point'].tolist(), width_px=record['width_px'],
        normal=record['normal'].tolist(), quality=record['quality'], tile_id=int(record['tile_id']))
        for record, keep in zip(records, inliers) if keep and record['paired']]
        if collect_width_samples else [])
    diagnostics['endpoint_normal_offsets_px'] = offsets.tolist()
    if compute_uncertainty:
        mark = perf_counter()
        diagnostics['uncertainty'] = line_observation_uncertainty(
            prior, geometry, samples, weights, tile_ids, visible)
        diagnostics['timings_ms']['uncertainty'] = (perf_counter() - mark) * 1000.
    return finish('block_lsd_svd', geometry, confidence, support, rms, width_samples)
