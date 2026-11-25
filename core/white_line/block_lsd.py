"""Finite parent-line observations from overlapping, contrast-normalized LSD tiles.

The supplied projection chooses a physical line, a search corridor and endpoint
identity. It never counts as image evidence. LSD supplies edges; paired bright
edges supply centre samples and independent pixel-width samples. A single edge
can supply a conservative centre using its polarity and the projected half-width,
but never supplies a measured width. Robust weighted SVD fits the centre samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from time import perf_counter

import cv2
import numpy as np

from ._optional import native_evidence_module, optional_module
from .observations import LineGeometry
from .observation_preprocessing import (resolve_observation_frame, line_observation_uncertainty,
                                        sample_observation_tile)
from .projected_regions import _clip_segment


@dataclass
class BlockLineObservation:
    """Global centre samples; final robust outliers have zero returned weight."""
    geometry: LineGeometry | None
    confidence: float
    support: float
    residual_px: float | None
    samples: np.ndarray
    weights: np.ndarray
    width_samples: list[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


def _sample(image, x, y):
    return cv2.remap(image, np.asarray(x, np.float32).reshape(1, -1),
        np.asarray(y, np.float32).reshape(1, -1), cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1)


def _sample_rows(image, x, ys):
    """Evaluate identical-x probes together without changing interpolation."""
    map_y = np.asarray(ys, np.float32)
    map_x = np.empty_like(map_y)
    map_x[:] = np.asarray(x, np.float32)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _edge_y(edge, x):
    return edge['y0'] + (np.asarray(x) - edge['x0']) * edge['slope']


def _tile_maps(p0, direction, normal_components, along_values):
    """Build the same pixel maps without an interleaved full float64 grid.

    Keep both products and the two additions in their original order. In
    particular, multiplying the float32 samples by float64 vectors before
    splitting x/y preserves promotion and subpixel rounding at tile borders.
    """
    anchors = p0 + along_values[:, None] * direction
    mx = (anchors[None, :, 0] + normal_components[:, None, 0]).astype(np.float32)
    my = (anchors[None, :, 1] + normal_components[:, None, 1]).astype(np.float32)
    return mx, my


def _normalize_lsd_tile(gray, valid, min_edge_contrast):
    """The shared byte-exact detector input, independent of detector execution."""
    values = gray[valid != 0]
    if values.size < 32:
        return None, 0., 'insufficient_observed_pixels'
    low, high = np.percentile(values, [5., 98.])
    dynamic = float(high - low)
    if dynamic < min_edge_contrast:
        return None, dynamic, 'insufficient_local_contrast'
    # Normalize each tile independently; all later evidence tests use the
    # untouched raw intensities, so contrast gain cannot create acceptance.
    gain = min(12., 220. / max(dynamic, 1.))
    enhanced = np.clip((gray.astype(np.float32, copy=False) - low) * gain + 15., 0, 255)
    invalid = valid == 0
    if np.any(invalid):
        enhanced[invalid] = float(np.median(values) - low) * gain + 15.
    enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
    return enhanced, dynamic, None


def _lsd_edges(gray, valid, detector, *, angle_tangent, min_length,
               min_edge_contrast, sample_spacing):
    enhanced, dynamic, reason = _normalize_lsd_tile(gray, valid, min_edge_contrast)
    if enhanced is None:
        return [], 0, 0., dynamic, reason
    started = perf_counter()
    detected = detector.detect(enhanced)
    elapsed = (perf_counter() - started) * 1000.
    return _detected_lsd_edges(gray, valid, detected, elapsed, dynamic,
        angle_tangent=angle_tangent, min_length=min_length,
        min_edge_contrast=min_edge_contrast, sample_spacing=sample_spacing)


def _detected_lsd_edges(gray, valid, detected, elapsed, dynamic, *, angle_tangent,
                        min_length, min_edge_contrast, sample_spacing):
    """Common ordered segment parsing/acceptance for serial or batched detection."""
    lines = detected[0] if isinstance(detected, tuple) else detected
    if lines is None:
        return [], 0, elapsed, dynamic, 'no_lsd_segments'
    lines = np.asarray(lines, np.float64).reshape(-1, 4)
    edges = _validate_lsd_edges(gray, valid, lines, angle_tangent=angle_tangent,
        min_length=min_length, min_edge_contrast=min_edge_contrast, sample_spacing=sample_spacing)
    return edges, len(lines), elapsed, dynamic, 'ok' if edges else 'no_valid_edges'


def _validate_lsd_edges(gray, valid, lines, *, angle_tangent, min_length,
                        min_edge_contrast, sample_spacing):
    """Validate detector segments; also used by a native capacity fallback."""
    edges = []
    for x0, y0, x1, y1 in lines:
        if not np.isfinite([x0, y0, x1, y1]).all():
            continue
        if x1 < x0:
            x0, y0, x1, y1 = x1, y1, x0, y0
        span = x1 - x0
        if span < min_length or abs(y1 - y0) > angle_tangent * span:
            continue
        slope = (y1 - y0) / span
        x = np.linspace(x0 + 1., x1 - 1., max(5, int(span / sample_spacing)))
        y = y0 + (x - x0) * slope
        valid_sides = _sample_rows(valid, x, (y - 2., y + 2.)) >= 1. - 1e-6
        good = valid_sides[0] & valid_sides[1]
        if np.count_nonzero(good) < max(4, math.ceil(.7 * len(x))):
            continue
        intensity_sides = _sample_rows(gray, x, (y + 2., y - 2.))
        difference = intensity_sides[0] - intensity_sides[1]
        contrast = float(np.median(difference[good]))
        if abs(contrast) < min_edge_contrast:
            continue
        edges.append(dict(x0=float(x0), x1=float(x1), y0=float(y0), slope=float(slope),
                          polarity=1 if contrast > 0 else -1, edge_contrast=abs(contrast)))
    return edges


def _native_tile(native, gray, valid, detector, **options):
    """Run optional C evidence kernels around the unchanged OpenCV detector.

    Unsupported tile inputs/candidate capacities use the general Python path;
    this is counted in diagnostics instead of silently dropping observations.
    """
    started = perf_counter()
    normalized = native.normalize_tile(gray, valid, options['min_edge_contrast'])
    if normalized is None:
        return None
    enhanced, contrast, reason = normalized
    if enhanced is None:
        return [], 0, 0, 0., contrast, reason, (perf_counter()-started)*1000., None
    mark = perf_counter()
    detected = detector.detect(enhanced)
    elapsed = (perf_counter()-mark)*1000.
    lines = detected[0] if isinstance(detected, tuple) else detected
    if lines is None:
        return [], 0, 0, elapsed, contrast, 'no_lsd_segments', (perf_counter()-started)*1000.-elapsed, None
    lines = np.asarray(lines, np.float64).reshape(-1, 4)
    # Live position-only observations need no Python width records. Keep the
    # private owned matrix until global de-duplication discards losing rows.
    sampler = (getattr(native, '_sample_tile_matrix', native.sample_tile)
               if not options.get('collect_width_samples', True) else native.sample_tile)
    result = sampler(gray, valid, lines, **options)
    if result is None:
        return None, len(lines), 0, elapsed, contrast, 'native_sampler_unsupported', (perf_counter()-started)*1000.-elapsed, lines
    records, retained = result
    return (records, len(lines), retained, elapsed, contrast, 'ok' if retained else 'no_valid_edges',
            (perf_counter()-started)*1000.-elapsed, None)


def _pair_samples(gray, valid, first, second, *, radius, along_start, prior,
                  tile_id, sample_spacing, search_radius, min_contrast,
                  max_pair_width, min_pair_overlap, basis=None):
    left, right = max(first['x0'], second['x0']), min(first['x1'], second['x1'])
    if right - left < min_pair_overlap:
        return []
    x = np.arange(left + 2., right - 1., sample_spacing)
    if len(x) < 3:
        return []
    upper, lower = _edge_y(first, x), _edge_y(second, x)
    widths = lower - upper
    middle = (upper + lower) * .5
    # These gates depend only on edge geometry. Impossible pairs cannot gain
    # support from pixel probes, so avoid remapping them. Keep the full probe
    # grid for partial support: OpenCV float interpolation can round differently
    # when changing its SIMD/tail boundary by dropping individual columns.
    good = ((widths >= 1.) & (widths <= max_pair_width)
            & (np.abs(middle - radius) <= search_radius))
    count = np.count_nonzero(good)
    if count < 3:
        return []
    outside = np.maximum(2., np.minimum(4., .3 * widths))
    valid_probes = _sample_rows(valid, x, (middle, upper - outside, lower + outside,
        upper + .25 * widths, lower - .25 * widths)) >= 1. - 1e-6
    good &= np.all(valid_probes, axis=0)
    if np.count_nonzero(good) < 3:
        return []
    intensities = _sample_rows(gray, x, (upper + .3 * widths, middle,
        lower - .3 * widths, upper - outside, lower + outside))
    paint = np.minimum.reduce(intensities[:3])
    background = np.maximum(intensities[3], intensities[4])
    contrast = paint - background
    good &= contrast >= min_contrast
    if np.count_nonzero(good) < 3:
        return []
    records = []
    direction, prior_normal = (prior.direction, prior.normal) if basis is None else basis[:2]
    # y differences are measured along the prior normal. Convert to the local
    # observed normal before exposing pixel width to the physical-width warm-up.
    observed_slope = .5 * (first['slope'] + second['slope'])
    normal_factor = 1. / math.hypot(1., observed_slope)
    observed_normal = (prior_normal - observed_slope * direction) * normal_factor
    for index in np.flatnonzero(good):
        along, normal = float(along_start + x[index]), float(middle[index] - radius)
        quality = float(contrast[index] / (contrast[index] + 10.))
        point = prior.p0 + along * direction + normal * prior_normal
        records.append(dict(point=point, along=along, offset=normal, quality=quality,
                            tile_id=tile_id, width_px=float(widths[index] * normal_factor),
                            normal=observed_normal.copy(), paired=True))
    return records


def _single_samples(gray, valid, edge, *, radius, along_start, prior, tile_id,
                    sample_spacing, min_contrast, single_edge_max_offset, basis=None,
                    covered_bins=None, bin_origin=0.):
    x = np.arange(edge['x0'] + 2., edge['x1'] - 1., sample_spacing)
    if len(x) < 3:
        return []
    along = along_start + x
    uncovered = None
    if covered_bins:
        # Use the same scalar bin calculation as record deduplication. Full
        # paired coverage needs neither prior-width interpolation nor probes.
        uncovered = np.fromiter((int(math.floor((float(value) - bin_origin) /
            sample_spacing)) not in covered_bins for value in along), bool, count=len(x))
        if not np.any(uncovered):
            return []
    edge_y = _edge_y(edge, x)
    direction, prior_normal, prior_length = ((prior.direction, prior.normal, prior.length)
                                            if basis is None else basis)
    anchors = prior.p0 + along[:, None] * direction
    fractions = (anchors-prior.p0) @ direction / prior_length
    expected = np.clip(prior.width0 + fractions*(prior.width1-prior.width0), .5, 4096)
    center = edge_y + edge['polarity'] * .5 * expected
    outside = edge_y - edge['polarity'] * 3.
    good = np.abs(center - radius) <= single_edge_max_offset
    if uncovered is not None:
        good &= uncovered
    count = np.count_nonzero(good)
    if count == 0:
        return []
    # Preserve the original probe grid for partial support, for the same float
    # interpolation arithmetic as the unpruned path.
    valid_probes = _sample_rows(valid, x, (center, outside)) >= 1. - 1e-6
    good &= valid_probes[0] & valid_probes[1]
    if not np.any(good):
        return []
    intensities = _sample_rows(gray, x, (center, outside))
    contrast = intensities[0] - intensities[1]
    good &= contrast >= min_contrast
    records = []
    for index in np.flatnonzero(good):
        normal = float(center[index] - radius)
        point = anchors[index] + normal * prior_normal
        quality = .6 * float(contrast[index] / (contrast[index] + 10.))
        records.append(dict(point=point, along=float(along[index]), offset=normal,
                            quality=quality, tile_id=tile_id, width_px=None, paired=False))
    return records


def _weighted_svd(points, weights):
    total = float(weights.sum())
    if total <= 1e-9:
        raise ValueError('No supported samples')
    center = np.sum(points * weights[:, None], axis=0) / total
    _, singular, vectors = np.linalg.svd((points - center) * np.sqrt(weights[:, None]),
                                       full_matrices=False)
    if len(singular) < 2 or singular[0] <= 1e-6:
        raise ValueError('Centre samples do not constrain a line')
    return center, vectors[0]


def _can_skip_tile_seeds(samples, base_weights, selectors):
    """Conservative bounds preserve exceptional/near-degenerate seed paths."""
    count = len(samples)
    if (count > 4096 or base_weights.dtype != np.dtype(np.float64)
            or samples.dtype.kind not in 'fiu' or not np.isfinite(samples).all()
            or np.any(samples < -1e6) or np.any(samples > 1e6)
            or not np.isfinite(base_weights).all()
            or np.any(base_weights < 1e-8) or np.any(base_weights > 1.)):
        return False
    total = float(base_weights.sum())
    if float(base_weights.min()) <= 8. * np.finfo(np.float64).eps * count * total:
        return False
    for selected in selectors:
        if np.count_nonzero(selected) < 6:
            continue
        tile_points, tile_weights = samples[selected], base_weights[selected]
        span = float(np.max(np.ptp(tile_points, axis=0)))
        if (float(tile_weights.sum()) <= 1e-9
                or math.sqrt(float(tile_weights.min())) * span / 2. <= 1e-3):
            return False
    return True


def _robust_weighted_svd(samples, base_weights, tile_ids, robust_inlier_px):
    """Shared centre fit; identical seed/IRLS mathematics for LSD and profiles."""
    selectors = [np.ones(len(samples), dtype=bool)]
    selectors.extend(tile_ids == tile for tile in np.unique(tile_ids))
    best_score, seed_inliers = None, None
    for seed_index, selected in enumerate(selectors):
        if np.count_nonzero(selected) < 6:
            continue
        seed_center, seed_direction = _weighted_svd(samples[selected], base_weights[selected])
        seed_normal = np.array([-seed_direction[1], seed_direction[0]])
        seed_errors = np.abs((samples - seed_center) @ seed_normal)
        consensus = seed_errors <= robust_inlier_px
        if np.count_nonzero(consensus) < 6:
            continue
        score = (float(base_weights[consensus].sum()),
                 -float(np.average(seed_errors[consensus], weights=base_weights[consensus])))
        if best_score is None or score > best_score:
            best_score, seed_inliers = score, consensus
        if (seed_index == 0 and np.all(consensus)
                and _can_skip_tile_seeds(samples, base_weights, selectors[1:])):
            # Strictly positive, separated total weight makes every proper
            # subset worse; equal-scoring full masks lead to identical fitting.
            # Tile span bounds keep legacy degenerate-error paths unpruned.
            break
    if seed_inliers is None:
        raise ValueError('No SVD seed has sufficient consensus')
    weights = base_weights * seed_inliers
    for _ in range(4):
        center, direction = _weighted_svd(samples, weights)
        normal = np.array([-direction[1], direction[0]])
        residuals = (samples - center) @ normal
        median = float(np.median(residuals))
        sigma = max(.35, 1.4826 * float(np.median(np.abs(residuals - median))))
        new_weights = base_weights * np.minimum(1., 1.5 * sigma / np.maximum(.01, np.abs(residuals)))
        fixed_point = (new_weights.dtype == weights.dtype and new_weights.shape == weights.shape
            and np.array_equal(new_weights.view(np.uint8), weights.view(np.uint8)))
        weights = new_weights
        if fixed_point:
            # Remaining rounds would call the same NumPy SVD on identical
            # bytes, producing the same residuals, sigma and weights again.
            break
    inliers = np.abs(residuals) <= min(robust_inlier_px, max(1.25, 3. * sigma))
    if np.count_nonzero(inliers) < 6:
        raise ValueError('insufficient robust inliers')
    center, direction = _weighted_svd(samples[inliers], weights[inliers])
    weights[~inliers] = 0.
    return center, direction, weights, inliers, int(np.count_nonzero(seed_inliers))


@dataclass
class FullLinePlan:
    """Picklable geometry/options only; input images remain caller-owned."""
    prior: LineGeometry
    frame_shape: tuple
    options: dict
    diagnostics: dict
    started: float
    radius: int
    prior_length: float
    prior_direction: np.ndarray
    prior_normal: np.ndarray
    basis: tuple
    visible: np.ndarray | None
    lower: object = None
    upper: object = None
    length: object = None
    tile_span: float = 0.
    starts: np.ndarray | None = None
    normal_components: np.ndarray | None = None
    along_values: tuple = ()
    early_reason: str | None = None


@dataclass
class TileGroupResult:
    tile_ids: tuple
    records: list
    diagnostics: dict


def prepare_full_line(frame_bgr, prior, *, occlusion_mask=None, tile_length_px=160,
                      overlap_px=24, search_radius_px=16., max_angle_deg=8.,
                      sample_spacing_px=8., min_segment_length_px=18.,
                      min_pair_overlap_px=24., min_edge_contrast=3., min_contrast=6.,
                      max_pair_width_px=64., single_edge_max_offset_px=3.,
                      min_support=.15, min_sample_span_px=32., max_tile_weight=1.,
                      robust_inlier_px=2., gray_image=None, prepared=None, backend='auto',
                      collect_width_samples=True, compute_uncertainty=True, diagnostics_level='full',
                      lsd_backend='opencv'):
    """Validate and prepare an immutable-coordinate tile plan, without detection."""
    started = perf_counter()
    if diagnostics_level not in ('full', 'minimal'):
        raise ValueError('diagnostics_level must be full or minimal')
    if not isinstance(collect_width_samples, (bool, np.bool_)):
        raise ValueError('collect_width_samples must be boolean')
    if not isinstance(compute_uncertainty, (bool, np.bool_)):
        raise ValueError('compute_uncertainty must be boolean')
    shared = resolve_observation_frame(frame_bgr, prepared,
        occlusion_mask=occlusion_mask, gray_image=gray_image, allow_local=True)
    if backend not in ('auto', 'python', 'native'):
        raise ValueError('backend must be auto, python or native')
    if lsd_backend not in ('opencv', 'cuda', 'cuda_optimized'):
        raise ValueError('lsd_backend must be opencv, cuda or cuda_optimized')
    native = None
    if backend != 'python':
        module = optional_module('_native_lsd') if backend == 'native' else native_evidence_module()
        if module is not None:
            status = module.backend_status()
            if status['available']:
                native = module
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
    diagnostics = dict(method='block_lsd_weighted_svd', lsd_refine='STD',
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
    if lsd_backend in ('cuda', 'cuda_optimized'):
        diagnostics['lsd_backend'] = lsd_backend
    diagnostics['diagnostics_level'] = diagnostics_level
    if diagnostics_level == 'full':
        diagnostics['tiles'] = []
    diagnostics.update(block_count=0, pixel_count=0, lsd_calls=0)
    diagnostics['timings_ms'].setdefault('native_evidence', 0.)
    diagnostics['timings_ms'].setdefault('uncertainty', 0.)
    planning_started = perf_counter()
    radius = int(math.ceil(.5 * max(prior.width0, prior.width1) + search_radius_px + 6.))
    prior_length = prior.length
    prior_direction = (prior.p1-prior.p0) / prior_length
    prior_normal = np.array([-prior_direction[1], prior_direction[0]])
    basis = (prior_direction, prior_normal, prior_length)
    visible = _clip_segment(np.stack((prior.p0, prior.p1)), -search_radius_px, -search_radius_px,
                            shape[1] - 1 + search_radius_px, shape[0] - 1 + search_radius_px)
    options = dict(tile_length_px=tile_length_px, overlap_px=overlap_px,
        search_radius_px=search_radius_px, max_angle_deg=max_angle_deg,
        sample_spacing_px=sample_spacing_px, min_segment_length_px=min_segment_length_px,
        min_pair_overlap_px=min_pair_overlap_px, min_edge_contrast=min_edge_contrast,
        min_contrast=min_contrast, max_pair_width_px=max_pair_width_px,
        single_edge_max_offset_px=single_edge_max_offset_px, min_support=min_support,
        min_sample_span_px=min_sample_span_px, max_tile_weight=max_tile_weight,
        robust_inlier_px=robust_inlier_px, backend=backend,
        collect_width_samples=collect_width_samples, compute_uncertainty=compute_uncertainty,
        diagnostics_level=diagnostics_level)
    if lsd_backend in ('cuda', 'cuda_optimized'):
        options['lsd_backend'] = lsd_backend
    plan = FullLinePlan(prior, tuple(frame_bgr.shape), options, diagnostics, started,
        radius, prior_length, prior_direction, prior_normal, basis, visible)
    if visible is None:
        plan.early_reason = 'parent_out_of_frame'
        diagnostics['timings_ms']['planning'] = (perf_counter()-planning_started)*1000.
        return plan, shared
    lower, upper = (visible - prior.p0) @ prior_direction
    plan.lower, plan.upper = lower, upper
    if upper - lower < min_sample_span_px:
        plan.early_reason = 'insufficient_visible_parent_length'
        diagnostics['timings_ms']['planning'] = (perf_counter()-planning_started)*1000.
        return plan, shared
    length = upper - lower
    tile_span = min(float(tile_length_px), float(length))
    starts = list(np.arange(lower, upper - tile_span + 1e-6, tile_length_px - overlap_px))
    last = upper - tile_span
    if not starts or last - starts[-1] > 1.:
        starts.append(last)
    normal_values = np.arange(-radius, radius + 1, dtype=np.float32)
    plan.length, plan.tile_span = length, tile_span
    # Retain NumPy float64 scalars after indexing/pickling; Python weak scalar
    # conversion changes NumPy 2.x fallback arithmetic on float32 evidence.
    plan.starts = np.asarray(starts, dtype=np.float64)
    plan.normal_components = normal_values[:, None] * prior_normal
    plan.along_values = tuple(np.arange(begin, min(upper, begin + tile_span) + .001,
                                       dtype=np.float32) for begin in plan.starts)
    diagnostics['timings_ms']['planning'] = (perf_counter()-planning_started)*1000.
    return plan, shared


def run_tile_group(plan, shared, tile_ids, *, detector=None, _cuda_batch=None):
    """Execute every requested tile in order; no cross-tile fitting occurs here."""
    started = perf_counter()
    if tuple(shared.frame_shape) != plan.frame_shape:
        raise ValueError('Tile context must have the prepared frame shape')
    tile_ids = tuple(tile_ids)
    if (plan.early_reason is not None or any(isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer)) or not 0 <= index < len(plan.starts)
            for index in tile_ids) or len(set(tile_ids)) != len(tile_ids)):
        raise ValueError('Tile IDs must be a unique valid subset of the prepared plan')
    search_radius_px = plan.options['search_radius_px']
    max_angle_deg = plan.options['max_angle_deg']
    sample_spacing_px = plan.options['sample_spacing_px']
    min_segment_length_px = plan.options['min_segment_length_px']
    min_pair_overlap_px = plan.options['min_pair_overlap_px']
    min_edge_contrast = plan.options['min_edge_contrast']
    min_contrast = plan.options['min_contrast']
    max_pair_width_px = plan.options['max_pair_width_px']
    single_edge_max_offset_px = plan.options['single_edge_max_offset_px']
    collect_width_samples = plan.options['collect_width_samples']
    diagnostics_level = plan.options['diagnostics_level']
    prior, lower = plan.prior, plan.lower
    radius, starts = plan.radius, plan.starts
    prior_direction, normal_components, basis = plan.prior_direction, plan.normal_components, plan.basis
    native = None
    if plan.diagnostics['evidence_backend'] == 'native':
        native = optional_module('_native_lsd')
    if detector is None:
        if plan.options.get('lsd_backend', 'opencv') in ('cuda', 'cuda_optimized'):
            # Explicit opt-in only. The optional module owns one persistent,
            # serialized detector context and reports unavailable CUDA as an
            # error; silently substituting the CPU detector would hide a failed
            # acceleration experiment. CPU sampling/evidence/fit stay shared.
            get_detector = optional_module('_cuda_lsd').get_detector
            detector = (get_detector(optimized=True)
                        if plan.options['lsd_backend'] == 'cuda_optimized' else get_detector())
        else:
            detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    full = diagnostics_level == 'full'
    diagnostics = dict(block_count=0, pixel_count=0, lsd_calls=0, lsd_segments=0,
        retained_edges=0, native_tiles=0, native_fallback_tiles=0,
        timings_ms=dict(sampling=0., lsd=0., native_evidence=0.))
    if full:
        diagnostics['tiles'] = []
    all_records = []
    batch = _cuda_batch
    if batch is not None and (native is not None or plan.options.get('lsd_backend') != 'cuda_optimized'
            or set(batch['tiles']) != set(tile_ids)):
        raise ValueError('Precomputed CUDA tiles must match an optimized Python-evidence plan')
    if (batch is None and native is None and plan.options.get('lsd_backend') in ('cuda', 'cuda_optimized') and
            callable(getattr(detector, 'detect_many', None))):
        # Bounded to this parent/group only. Keep original tile order and the
        # exact same enhanced uint8 inputs; no cross-tile fit or new threshold.
        cuda_tiles = optional_module('_cuda_tiles')
        batch = cuda_tiles._sample_cuda_tiles(plan, shared, tile_ids)
        cuda_tiles._detect_cuda_tiles(detector, [batch])
    batched = None if batch is None else batch['tiles']
    if batch is not None:
        diagnostics['timings_ms']['sampling'] += batch['sampling_ms']
        diagnostics.update(lsd_batch_calls=batch['batch_calls'], lsd_batch_tiles=len(batch['ids']),
                           lsd_tile_timing='equal_share_of_synchronous_batch')
        if _cuda_batch is not None:
            diagnostics['lsd_batch_scope'] = 'frame'
    for tile_id in tile_ids:
        begin = starts[tile_id]
        along_values = plan.along_values[tile_id]
        if batched is None:
            mark = perf_counter()
            mx, my = _tile_maps(prior.p0, prior_direction, normal_components, along_values)
            tile, valid = sample_observation_tile(shared, mx, my)
            diagnostics['timings_ms']['sampling'] += (perf_counter() - mark) * 1000.
        else:
            tile, valid, detected, batch_elapsed, batch_dynamic, batch_reason = batched[tile_id]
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
            edge_options = dict(angle_tangent=math.tan(math.radians(max_angle_deg)),
                min_length=min_segment_length_px, min_edge_contrast=min_edge_contrast,
                sample_spacing=sample_spacing_px)
            if batched is None:
                edges, count, elapsed, contrast, reason = _lsd_edges(tile, valid, detector, **edge_options)
            elif batch_reason is not None:
                edges, count, elapsed, contrast, reason = [], 0, 0., batch_dynamic, batch_reason
            else:
                edges, count, elapsed, contrast, reason = _detected_lsd_edges(
                    tile, valid, detected, batch_elapsed, batch_dynamic, **edge_options)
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
        diagnostics['block_count'] += 1
        diagnostics['pixel_count'] += int(tile.size)
        diagnostics['lsd_calls'] += int(reason not in ('insufficient_observed_pixels', 'insufficient_local_contrast'))
        if full:
            diagnostics['tiles'].append(dict(tile_id=tile_id, along_start_px=float(begin),
                along_end_px=float(along_values[-1]), lsd_segments=count, retained_edges=retained_edges,
                evidence_backend='native' if native_result is not None else 'python',
                tile_shape=list(tile.shape),
                lsd_called=reason not in ('insufficient_observed_pixels', 'insufficient_local_contrast'),
                candidate_samples=len(records), paired_samples=(int(np.count_nonzero(records[:, 8]))
                    if isinstance(records, np.ndarray) else sum(r['paired'] for r in records)),
                local_contrast=contrast, reason=reason))
        all_records.append((tile_id, records))
    diagnostics['timings_ms']['total'] = (perf_counter()-started)*1000.
    if _cuda_batch is not None:
        diagnostics['timings_ms']['total'] += batch['preparation_ms'] + sum(
            value[3] for value in batch['tiles'].values())
    return TileGroupResult(tuple(map(int, tile_ids)), all_records, diagnostics)


def merge_full_line(plan, groups):
    """Restore original tile order, then apply unchanged de-duplication and SVD."""
    merge_started = perf_counter()
    groups = tuple(groups)
    search_radius_px = plan.options['search_radius_px']
    max_angle_deg = plan.options['max_angle_deg']
    sample_spacing_px = plan.options['sample_spacing_px']
    min_support = plan.options['min_support']
    min_sample_span_px = plan.options['min_sample_span_px']
    max_tile_weight = plan.options['max_tile_weight']
    robust_inlier_px = plan.options['robust_inlier_px']
    collect_width_samples = plan.options['collect_width_samples']
    compute_uncertainty = plan.options['compute_uncertainty']
    diagnostics_level = plan.options['diagnostics_level']
    started, prior, visible = plan.started, plan.prior, plan.visible
    lower, length = plan.lower, plan.length
    prior_direction, prior_normal = plan.prior_direction, plan.prior_normal
    diagnostics = {**plan.diagnostics, 'timings_ms': dict(plan.diagnostics['timings_ms'])}
    if diagnostics_level == 'full':
        diagnostics['tiles'] = []
    ordered = {}
    for group in groups:
        for tile_id, records in group.records:
            if tile_id in ordered:
                raise ValueError('Tile groups must partition the prepared tiles exactly once')
            ordered[tile_id] = records
        for name in ('block_count', 'pixel_count', 'lsd_calls', 'lsd_segments', 'retained_edges',
                     'native_tiles', 'native_fallback_tiles'):
            diagnostics[name] += group.diagnostics[name]
        for name in ('sampling', 'lsd', 'native_evidence'):
            diagnostics['timings_ms'][name] += group.diagnostics['timings_ms'][name]
        if 'lsd_batch_calls' in group.diagnostics:
            for name in ('lsd_batch_calls', 'lsd_batch_tiles'):
                diagnostics[name] = diagnostics.get(name, 0) + group.diagnostics[name]
            diagnostics['lsd_tile_timing'] = group.diagnostics['lsd_tile_timing']
            if 'lsd_batch_scope' in group.diagnostics:
                diagnostics['lsd_batch_scope'] = group.diagnostics['lsd_batch_scope']
        if diagnostics_level == 'full':
            diagnostics['tiles'].extend(group.diagnostics['tiles'])
    expected = set() if plan.early_reason is not None else set(range(len(plan.starts)))
    if set(ordered) != expected:
        raise ValueError('Tile groups must partition the prepared tiles exactly once')
    if diagnostics_level == 'full':
        diagnostics['tiles'].sort(key=lambda item: item['tile_id'])
    diagnostics['timings_ms']['tile_processing'] = sum(group.diagnostics['timings_ms']['total'] for group in groups)
    all_records = [(tile_id, ordered[tile_id]) for tile_id in sorted(ordered)]
    samples = np.empty((0, 2), np.float64)
    weights = np.empty(0, np.float64)
    def finish(reason, geometry=None, confidence=0., support=0., residual=None, widths=None):
        diagnostics['reason'] = reason
        diagnostics['timings_ms']['merge_fit'] = (perf_counter() - merge_started) * 1000.
        diagnostics['timings_ms']['total'] = (perf_counter() - started) * 1000.
        return BlockLineObservation(geometry, float(confidence), float(support), residual,
                                    samples.copy(), weights.copy(), widths or [], diagnostics)
    if plan.early_reason is not None:
        return finish(plan.early_reason)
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

def observe_full_lines_cuda(frame_bgr, priors, *, prepared=None, **options):
    """Route frame-level tile batching to the optional optimized CUDA backend."""
    return optional_module('_cuda_tiles').observe_full_lines_cuda(
        frame_bgr, priors, prepared=prepared, **options)


def observe_full_line(frame_bgr, prior, *, occlusion_mask=None, tile_length_px=160,
                      overlap_px=24, search_radius_px=16., max_angle_deg=8.,
                      sample_spacing_px=8., min_segment_length_px=18.,
                      min_pair_overlap_px=24., min_edge_contrast=3., min_contrast=6.,
                      max_pair_width_px=64., single_edge_max_offset_px=3.,
                      min_support=.15, min_sample_span_px=32., max_tile_weight=1.,
                      robust_inlier_px=2., gray_image=None, prepared=None, backend='auto',
                      collect_width_samples=True, compute_uncertainty=True, diagnostics_level='full',
                      lsd_backend='opencv'):
    """Observe all tiles serially through the same plan/group/merge pipeline.

    Full diagnostics retain ordered per-tile records; minimal diagnostics omit
    those dictionaries and retain complete aggregate workload/fit diagnostics.
    ``pixel_count`` includes overlap and every sampled tile pixel. Tile timers
    report summed work; total reports this synchronous call's wall time.
    ``lsd_backend='cuda'`` or ``'cuda_optimized'`` selects the optional detector; the
    separate ``backend`` option still selects CPU appearance/evidence kernels.
    """
    plan, shared = prepare_full_line(frame_bgr, prior, occlusion_mask=occlusion_mask,
        tile_length_px=tile_length_px, overlap_px=overlap_px, search_radius_px=search_radius_px,
        max_angle_deg=max_angle_deg, sample_spacing_px=sample_spacing_px,
        min_segment_length_px=min_segment_length_px, min_pair_overlap_px=min_pair_overlap_px,
        min_edge_contrast=min_edge_contrast, min_contrast=min_contrast,
        max_pair_width_px=max_pair_width_px, single_edge_max_offset_px=single_edge_max_offset_px,
        min_support=min_support, min_sample_span_px=min_sample_span_px,
        max_tile_weight=max_tile_weight, robust_inlier_px=robust_inlier_px,
        gray_image=gray_image, prepared=prepared, backend=backend,
        collect_width_samples=collect_width_samples, compute_uncertainty=compute_uncertainty,
        diagnostics_level=diagnostics_level, lsd_backend=lsd_backend)
    groups = [] if plan.early_reason is not None else [run_tile_group(plan, shared, range(len(plan.starts)))]
    return merge_full_line(plan, groups)
