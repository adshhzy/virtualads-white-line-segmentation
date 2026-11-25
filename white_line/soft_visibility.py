"""Stateless current-pixel evidence with a soft geometric prior.

Scores are uncalibrated appearance evidence, not semantic paint probabilities
or alpha. Geometry bounds a finite search neighbourhood but does not clip the
output to the narrow predicted band. Caller-supplied occlusion masks use nonzero
for excluded pixels, including background samples and interpolation footprints.
Weak paint needs current positive contrast and image-supported line structure.
The default background mode preserves weak-line-v3 pixel evidence exactly.
The opt-in robust_weak mode smooths weak background evidence and keeps the
post-cap soft geometry penalty; its real-photo stability is not uniformly better.
The score maps its actual acceptance threshold to .58 explicitly. It never
fills a dark/occluded hole just because the neighbouring line is continuous.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from experiments.legacy.observations import LineGeometry, clip_geometry


@dataclass
class PixelEvidence:
    confidence: np.ndarray  # float32 HxW in [0, 1], uncalibrated
    search_mask: np.ndarray  # uint8 HxW, 0/255
    eligible: np.ndarray  # bool HxW: current appearance/background/occlusion gate
    diagnostics: dict
    structural_support: np.ndarray | None = None  # float32 HxW in [0, 1]


def _masked_median(values, valid):
    """Small fixed-size row medians without all-NaN warnings or Python loops."""
    count = np.sum(valid, axis=-1)
    ordered = np.sort(np.where(valid, values, np.inf), axis=-1)
    low = np.maximum(0, (count - 1) // 2)[..., None]
    high = np.maximum(0, count // 2)[..., None]
    median = .5 * (np.take_along_axis(ordered, low, axis=-1)[..., 0]
                   + np.take_along_axis(ordered, high, axis=-1)[..., 0])
    return np.where(count > 0, median, 0.), count


def _masked_median_three(values, valid):
    """Exact median of three uint8-derived samples without sorting/take arrays."""
    count = valid.sum(axis=-1)
    first, second, third = values[..., 0], values[..., 1], values[..., 2]
    total = (np.where(valid[..., 0], first, 0.)
             + np.where(valid[..., 1], second, 0.)
             + np.where(valid[..., 2], third, 0.))
    middle = (first + second + third - np.minimum(np.minimum(first, second), third)
              - np.maximum(np.maximum(first, second), third))
    return np.where(count == 3, middle, np.where(count == 2, total * .5, total)), count


class SoftVisibilityEstimator:
    def __init__(self, search_margin_px=6., max_search_margin_px=32.,
                 uncertainty_gain=2., n_profiles=64, background_samples=4,
                 background_step_px=2., background_guard_px=2.,
                 min_background_samples=4, min_contrast=8., noise_gain=2.,
                 weak_contrast_ratio=.6, weak_min_contrast=4.2,
                 max_noise_threshold=24., structure_weak_cap=7.,
                 structure_contrast_ratio=.45, background_mode="v3"):
        if background_mode not in ("v3", "robust_weak"):
            raise ValueError('background_mode must be v3 or robust_weak')
        self.background_mode = background_mode
        positive = (search_margin_px, max_search_margin_px, background_step_px,
                    background_guard_px, min_contrast, noise_gain, weak_min_contrast,
                    max_noise_threshold, structure_weak_cap)
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError('Spatial evidence scales must be finite and positive')
        if (not math.isfinite(uncertainty_gain) or uncertainty_gain < 0
                or max_search_margin_px < search_margin_px):
            raise ValueError('Invalid uncertainty/search bounds')
        if (not math.isfinite(weak_contrast_ratio) or not 0 < weak_contrast_ratio <= 1
                or weak_min_contrast > min_contrast):
            raise ValueError('Weak contrast gate must be positive and no stronger than the strong gate')
        if (not math.isfinite(structure_contrast_ratio)
                or not 0 < structure_contrast_ratio <= 1):
            raise ValueError('Structure contrast ratio must be in (0, 1]')
        if (not isinstance(n_profiles, int) or n_profiles < 8
                or not isinstance(background_samples, int) or background_samples < 2
                or not isinstance(min_background_samples, int)
                or not 1 <= min_background_samples <= background_samples * 3):
            raise ValueError('Invalid background sample counts')
        self.search_margin_px = float(search_margin_px)
        self.max_search_margin_px = float(max_search_margin_px)
        self.uncertainty_gain = float(uncertainty_gain)
        self.n_profiles = n_profiles
        self.background_samples = background_samples
        self.background_step_px = float(background_step_px)
        self.background_guard_px = float(background_guard_px)
        self.min_background_samples = min_background_samples
        self.min_contrast = float(min_contrast)
        self.noise_gain = float(noise_gain)
        self.weak_contrast_ratio = float(weak_contrast_ratio)
        self.weak_min_contrast = float(weak_min_contrast)
        if max_noise_threshold < min_contrast or structure_weak_cap < weak_min_contrast:
            raise ValueError('Threshold caps must cover their minimum contrasts')
        self.max_noise_threshold = float(max_noise_threshold)
        self.structure_weak_cap = float(structure_weak_cap)
        self.structure_contrast_ratio = float(structure_contrast_ratio)

    def processing_bounds(self, shape, geometry, uncertainty_px=0.):
        """Conservative xyxy crop enclosing the complete line and its samples.

        Bounds are image coordinates with exclusive right/bottom edges. A caller
        may crop the image/mask and translate geometry by (-x0, -y0), then place
        the returned evidence back into full-frame zero arrays. Missing or
        off-image geometry falls back to the whole image; compute returns empty
        evidence for those cases. The padding also covers along-line samples,
        bilinear interpolation footprints, and rasterisation rounding.
        """
        if len(shape) < 2 or min(shape[:2]) < 2:
            raise ValueError('shape must contain H/W >= 2')
        if not math.isfinite(uncertainty_px) or uncertainty_px < 0:
            raise ValueError('uncertainty_px must be finite and nonnegative')
        h, w = int(shape[0]), int(shape[1])
        if geometry is None:
            return 0, 0, w, h
        if not isinstance(geometry, LineGeometry):
            raise ValueError('geometry must be a LineGeometry or None')
        line = clip_geometry(geometry, shape)
        if line is None:
            return 0, 0, w, h
        margin = min(self.max_search_margin_px,
                     self.search_margin_px + self.uncertainty_gain * uncertainty_px)
        padding = (max(line.width0, line.width1) * .5 + margin
                   + self.background_guard_px
                   + max(4., self.background_step_px * (self.background_samples - 1))
                   + 2. + 2.)
        low = np.minimum(line.p0, line.p1) - padding
        high = np.maximum(line.p0, line.p1) + padding
        return (max(0, int(np.floor(low[0]))), max(0, int(np.floor(low[1]))),
                min(w, int(np.ceil(high[0])) + 1), min(h, int(np.ceil(high[1])) + 1))

    def compute(self, image_bgr, geometry, occlusion_mask=None, uncertainty_px=0.):
        if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
                or image_bgr.ndim != 3 or image_bgr.shape[2] != 3
                or min(image_bgr.shape[:2]) < 2):
            raise ValueError('image_bgr must be a uint8 HxWx3 image with H/W >= 2')
        if not math.isfinite(uncertainty_px) or uncertainty_px < 0:
            raise ValueError('uncertainty_px must be finite and nonnegative')
        shape = image_bgr.shape[:2]
        if (occlusion_mask is not None and
                (not isinstance(occlusion_mask, np.ndarray) or occlusion_mask.shape != shape)):
            raise ValueError('occlusion_mask must have the image HxW shape')
        confidence = np.zeros(shape, np.float32)
        eligible = np.zeros(shape, bool)
        structure = np.zeros(shape, np.float32)
        empty = np.zeros(shape, np.uint8)
        margin = min(self.max_search_margin_px,
                     self.search_margin_px + self.uncertainty_gain * uncertainty_px)
        diagnostics = dict(background_mode=self.background_mode, score_is_calibrated_probability=False,
                           semantics='current_local_appearance_not_semantic_segmentation',
                           search_margin_px=float(margin), search_pixels=0,
                           background_valid_fraction=0., eligible_fraction=0.,
                           weak_contrast_ratio=self.weak_contrast_ratio,
                           weak_min_contrast=self.weak_min_contrast,
                           background_profile_count=self.n_profiles)
        if geometry is None:
            diagnostics['reason'] = 'no_geometry'
            return PixelEvidence(confidence, empty, eligible, diagnostics, structure)
        if not isinstance(geometry, LineGeometry):
            raise ValueError('geometry must be a LineGeometry or None')
        line = clip_geometry(geometry, shape)
        if line is None:
            diagnostics['reason'] = 'centreline_outside_image'
            return PixelEvidence(confidence, empty, eligible, diagnostics, structure)
        # Use analytic pixel-centre distance for the finite search boundary.
        # Polygon rasterisation extends endpoints according to canvas corners,
        # changing a few edge pixels when the identical image is safely cropped.
        # Analytic distance is translation-invariant and leaves geometry soft
        # everywhere inside this deliberately wider neighbourhood.
        x0, y0, x1, y1 = self.processing_bounds(shape, line, uncertainty_px)
        direction, normal = line.direction, line.normal
        # Enumerate only a narrow strip along the dominant axis. A diagonal
        # spanning 1080p should not need several dense full-frame float arrays.
        corners = np.array([[x0, y0], [x1 - 1, y0], [x0, y1 - 1], [x1 - 1, y1 - 1]])
        extent = float(np.max(line.widths_at(corners))) * .5 + margin
        major = 1 if abs(direction[1]) >= abs(direction[0]) else 0
        minor = 1 - major
        starts, ends = (x0, y0), (x1, y1)
        major_values = np.arange(starts[major], ends[major], dtype=np.int32)
        minor_centers = (line.p0[minor] + (major_values - line.p0[major])
                         * (direction[minor] / direction[major]))
        radius = int(np.ceil(extent / abs(normal[minor]))) + 1
        offsets = np.arange(-radius, radius + 1, dtype=np.int32)
        minor_values = np.floor(minor_centers).astype(np.int32)[:, None] + offsets
        major_grid = np.broadcast_to(major_values[:, None], minor_values.shape)
        inside = (minor_values >= starts[minor]) & (minor_values < ends[minor])
        coordinates = np.empty((int(np.count_nonzero(inside)), 2), np.int32)
        coordinates[:, major], coordinates[:, minor] = major_grid[inside], minor_values[inside]
        delta = coordinates - line.p0
        signed_distance, along_distance = delta @ normal, delta @ direction
        local_width = np.clip(line.width0 + along_distance
                              * ((line.width1 - line.width0) / line.length), .5, 4096)
        coordinates = coordinates[np.abs(signed_distance) <= local_width * .5 + margin + 1e-7]
        search = empty
        if not len(coordinates):
            diagnostics['reason'] = 'empty_search'
            return PixelEvidence(confidence, search, eligible, diagnostics, structure)
        xs, ys = coordinates[:, 0], coordinates[:, 1]
        search[ys, xs] = 255
        points = coordinates.astype(np.float32)

        # Profiles span the actual centreline/image intersection. At each anchor,
        # sample 4 normal offsets x 3 nearby along-line offsets on EACH side.
        fractions = np.linspace(0., 1., self.n_profiles)
        centers = line.p0 + fractions[:, None] * (line.p1 - line.p0)
        half_width = line.widths_at(centers) * .5
        normal_offsets = (half_width[:, None] + margin + self.background_guard_px
                          + np.arange(self.background_samples) * self.background_step_px)
        along_offsets = np.array([-2., 0., 2.])
        samples = (centers[:, None, None, None, :]
                   + np.array([-1., 1.])[None, :, None, None, None]
                   * normal_offsets[:, None, None, :, None] * normal
                   + along_offsets[None, None, :, None, None] * direction)
        samples = samples.reshape(self.n_profiles, 2, -1, 2)
        sample_x, sample_y = samples[..., 0], samples[..., 1]
        h, w = shape
        valid = ((sample_x >= 0) & (sample_x <= w - 1)
                 & (sample_y >= 0) & (sample_y <= h - 1))

        # Convert only the enclosing rectangle. Out-of-frame samples remain
        # invalid; constant borders are never accepted as observed background.
        valid_x, valid_y = sample_x[valid], sample_y[valid]
        x0 = max(0, int(np.floor(min(float(xs.min()), float(valid_x.min()) if valid_x.size else w))) - 1)
        y0 = max(0, int(np.floor(min(float(ys.min()), float(valid_y.min()) if valid_y.size else h))) - 1)
        x1 = min(w, int(np.ceil(max(float(xs.max()), float(valid_x.max()) if valid_x.size else 0))) + 2)
        y1 = min(h, int(np.ceil(max(float(ys.max()), float(valid_y.max()) if valid_y.size else 0))) + 2)
        # Structure always samples outer offsets 0/2/4, independently of the
        # configurable background spacing. Do not mistake an internal crop edge
        # for unknown image data when background samples are close together.
        extra = int(np.ceil(max(0., 4. - self.background_step_px * (self.background_samples - 1))))
        if extra:
            x0, y0 = max(0, x0 - extra), max(0, y0 - extra)
            x1, y1 = min(w, x1 + extra), min(h, y1 + extra)
        gray = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        map_shape = (self.n_profiles * 2, self.background_samples * 3)
        mx = (sample_x.astype(np.float32) - x0).reshape(map_shape)
        my = (sample_y.astype(np.float32) - y0).reshape(map_shape)
        values = cv2.remap(gray, mx, my, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT).reshape(valid.shape).astype(np.float32)
        if occlusion_mask is not None:
            # Float linear interpolation rejects a sample whenever any contributing
            # source pixel is occluded, not merely the nearest source pixel.
            blocked = (occlusion_mask[y0:y1, x0:x1] != 0).astype(np.float32)
            sampled_blocked = cv2.remap(blocked, mx, my, cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT).reshape(valid.shape)
            valid &= sampled_blocked == 0
        medians, counts = _masked_median(values, valid)
        deviations = np.abs(values - medians[..., None])
        mad, _ = _masked_median(deviations, valid)
        side_valid = counts >= self.min_background_samples
        side_count = side_valid.sum(axis=1)
        profile_valid = side_count > 0
        background = np.sum(np.where(side_valid, medians, 0.), axis=1) / np.maximum(side_count, 1)
        noise = np.max(np.where(side_valid, 1.4826 * mad, 0.), axis=1)
        # Different left/right turf tones are not the same as within-side noise.
        disagreement = np.where(side_count == 2, np.abs(medians[:, 0] - medians[:, 1]), 0.)
        thresholds = np.minimum(self.max_noise_threshold,
                                np.maximum(self.min_contrast, self.noise_gain * noise)
                                + .1 * disagreement)
        thresholds *= np.where(side_count == 1, 1.25, 1.)
        reliability = np.where(side_count == 1, .9, 1.)

        along = (points - line.p0) @ direction
        index_float = along * ((self.n_profiles - 1) / line.length)
        in_span = (index_float >= -1e-7) & (index_float <= self.n_profiles - 1 + 1e-7)
        index_float = np.clip(index_float, 0, self.n_profiles - 1)
        lower = np.floor(index_float).astype(np.intp)
        upper = np.minimum(lower + 1, self.n_profiles - 1)
        weight = index_float - lower
        # No interpolation across an invalid background profile. Unknown remains
        # unknown even if neighbouring profiles happen to have useful evidence.
        background_valid = in_span & profile_valid[lower] & profile_valid[upper]
        background_valid |= in_span & (weight < 1e-7) & profile_valid[lower]
        def interpolate(array):
            return array[lower] * (1. - weight) + array[upper] * weight
        local_background = interpolate(background)
        threshold = interpolate(thresholds)
        contrast = gray[ys - y0, xs - x0].astype(np.float32) - local_background
        distance = np.abs((points - line.p0) @ normal)
        local_half = line.widths_at(points) * .5
        outside_fraction = np.clip((distance - local_half) / margin, 0., 1.)
        threshold *= 1. + .35 * outside_fraction ** 2

        # Any eventual keep gate is >= weak_min_contrast. Dark, unknown and
        # externally occluded pixels can never contribute an output, so avoid
        # twelve structure samples and their temporary arrays for those pixels.
        active_mask = background_valid & (contrast > self.weak_min_contrast)
        if occlusion_mask is not None:
            active_mask &= occlusion_mask[ys, xs] == 0
        active = np.flatnonzero(active_mask)
        active_points = points[active]

        # Test image structure in line coordinates, only at the narrow search
        # pixels. Symmetric along-line observations reject isolated bright turf;
        # two outer transverse observations reject a broad illuminated patch.
        # All samples are observed pixels, never synthetic closing/filling.
        along_offsets_structure = np.array([-6., -4., -2., 2., 4., 6.], np.float32)
        along_points = active_points[:, None, :] + along_offsets_structure[None, :, None] * direction
        dense_count = 0
        unresolved = np.empty(0, np.intp)
        strong_context = np.zeros(active.size, bool)
        if self.background_mode == "v3":
            projected = active_points - ((active_points - line.p0) @ normal)[:, None] * normal
            side_radius = local_half[active] + margin + self.background_guard_px
            side_radii = side_radius[:, None] + np.array([0., 2., 4.])
            side_points = (projected[:, None, None, :] + np.array([-1., 1.])[None, :, None, None]
                           * side_radii[:, None, :, None] * normal)
        else:
            # Background sides depend on along-line position, not on each candidate
            # pixel's transverse position. Sample them once at <=2px spacing and
            # robustly combine a 3x3 neighbourhood on each side. This avoids repeated
            # sampling across the line width and suppresses isolated background
            # texture without smoothing a short broad bright patch into distant turf.
            dense_count = max(8, int(np.ceil(line.length / 2.)) + 1) if active.size else 0
            dense_fraction = np.linspace(0., 1., dense_count)
            dense_centers = line.p0 + dense_fraction[:, None] * (line.p1 - line.p0)
            side_radii = (line.widths_at(dense_centers)[:, None] * .5 + margin
                          + self.background_guard_px + np.array([0., 2., 4.]))
            side_points = (dense_centers[:, None, None, None, :]
                           + np.array([-1., 1.])[None, :, None, None, None]
                           * side_radii[:, None, None, :, None] * normal
                           + np.array([-2., 0., 2.])[None, None, :, None, None] * direction)

        def sample_points(sample_points):
            result = np.empty(sample_points.shape[:-1], np.float32)
            observed = np.empty(sample_points.shape[:-1], bool)
            # cv2.remap limits both map dimensions to <32767; keep each narrow
            # strip batch bounded even for long 1080p diagonal lines.
            for start in range(0, len(sample_points), 16000):
                stop = min(start + 16000, len(sample_points))
                current = sample_points[start:stop]
                sx = current[..., 0].astype(np.float32)
                sy = current[..., 1].astype(np.float32)
                good = ((sx >= x0) & (sx <= x1 - 1) & (sy >= y0) & (sy <= y1 - 1))
                sample_values = cv2.remap(gray, sx - x0, sy - y0, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT)
                if occlusion_mask is not None:
                    excluded = cv2.remap(blocked, sx - x0, sy - y0, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_CONSTANT)
                    good &= excluded == 0
                result[start:stop], observed[start:stop] = sample_values, good
            return result, observed

        along_values, along_observed = sample_points(along_points)
        if self.background_mode == "v3":
            side_shape = side_points.shape[:-1]
            side_values, side_observed = sample_points(side_points.reshape(-1, 6, 2))
            side_values, side_observed = side_values.reshape(side_shape), side_observed.reshape(side_shape)
            side_values, side_counts = _masked_median_three(side_values, side_observed)
            side_observed = side_counts >= 2
        else:
            side_values, side_observed = sample_points(side_points.reshape(-1, 9, 2))
            side_values, side_counts = _masked_median(side_values, side_observed)
            side_values, side_observed = side_values.reshape(-1, 2), (side_counts >= 4).reshape(-1, 2)
            dense_index = np.clip(along[active] * ((dense_count - 1) / line.length), 0, dense_count - 1)
            dense_lower = np.floor(dense_index).astype(np.intp)
            dense_upper = np.minimum(dense_lower + 1, dense_count - 1)
            dense_weight = (dense_index - dense_lower)[:, None]
            side_valid_here = side_observed[dense_lower] & side_observed[dense_upper]
            side_valid_here |= (dense_weight < 1e-7) & side_observed[dense_lower]
            side_lower, side_upper = side_values[dense_lower], side_values[dense_upper]
            side_values = side_lower * (1. - dense_weight) + side_upper * dense_weight
            # Interpolating a sharp turf/highlight boundary downwards can fabricate
            # positive contrast at the boundary of a broad illuminated patch. Keep
            # the observed upper envelope across a strong side-background edge.
            observed_edge = (side_observed[dense_lower] & side_observed[dense_upper]
                             & (np.abs(side_upper - side_lower) > self.min_contrast))
            side_values = np.where(observed_edge,
                                   np.maximum(side_lower, side_upper), side_values)
            side_observed = side_valid_here
            # A two-pixel profile grid can straddle an explicit occlusion edge even
            # when this candidate's own transverse samples are unoccluded. Resolve
            # only those unknown cases at the exact current position; never borrow
            # an observed value across a missing/occluded profile.
            # Strong paint and its partially covered edge pixels keep the original
            # exact transverse check. Only weak contexts use background smoothing,
            # preventing strong paint neighbours from creating a faint outer halo.
            context_contrast = np.sum(np.where(along_observed,
                np.maximum(along_values - local_background[active, None], 0.), 0.), axis=1)
            context_contrast /= np.maximum(along_observed.sum(axis=1), 1)
            # Blend continuously: weak context uses dense medians; context at twice
            # the strong gate uses exact samples. Smoothstep avoids a hard method
            # switch near a single contrast ratio across consecutive frames.
            transition = np.clip(context_contrast / threshold[active] - 1., 0., 1.)
            exact_blend = transition * transition * (3. - 2. * transition)
            strong_context = exact_blend == 1.
            unresolved = np.flatnonzero(~side_observed.all(axis=1) | (exact_blend > 0.))
            if unresolved.size:
                projected = active_points[unresolved] - ((active_points[unresolved] - line.p0) @ normal)[:, None] * normal
                exact_radius = local_half[active[unresolved]] + margin + self.background_guard_px
                exact_points = (projected[:, None, None, :]
                                + np.array([-1., 1.])[None, :, None, None]
                                * (exact_radius[:, None, None, None] + np.array([0., 2., 4.])[None, None, :, None]) * normal)
                exact_values, exact_observed = sample_points(exact_points.reshape(-1, 6, 2))
                exact_values, exact_counts = _masked_median_three(exact_values.reshape(-1, 2, 3), exact_observed.reshape(-1, 2, 3))
                dense_valid = side_observed[unresolved]
                exact_valid = exact_counts >= 2
                mixing = exact_blend[unresolved, None]
                blended_values = (1. - mixing) * side_values[unresolved] + mixing * exact_values
                side_values[unresolved] = np.where(dense_valid, blended_values, exact_values)
                side_observed[unresolved] = ((dense_valid & ((mixing == 0.) | exact_valid))
                                            | (~dense_valid & exact_valid))
        # Background changes only slowly over six pixels; use the same robust
        # local baseline for symmetry. Do not infer support across a masked gap.
        along_positive = along_observed & (along_values - local_background[active, None]
                                           > self.weak_min_contrast)
        available = np.maximum(along_observed.sum(axis=1), 1)
        along_support = along_positive.sum(axis=1) / available
        backward = along_positive[:, :3].any(axis=1) | ~along_observed[:, :3].any(axis=1)
        forward = along_positive[:, 3:].any(axis=1) | ~along_observed[:, 3:].any(axis=1)
        symmetric = backward & forward & (along_positive.sum(axis=1) >= 2)
        pixel_gray = gray[ys[active] - y0, xs[active] - x0].astype(np.float32)
        side_positive = side_observed & (pixel_gray[:, None] - side_values > self.weak_min_contrast)
        side_count_current = side_observed.sum(axis=1)
        # A border/occlusion may leave one observed side. It can support strong
        # paint through the conservative threshold, never the weak-line route.
        paired = (side_positive | ~side_observed).all(axis=1) & (side_count_current > 0)
        active_structured = paired & symmetric & (along_support >= .75) & (side_count_current == 2)
        active_supported = paired & symmetric & (along_support >= .75)
        # At a real paint segment endpoint, current bright paint still exists
        # although one along direction is dark. Admit that strong endpoint only
        # with >=3/6 positive observations; no empty pixel is ever filled.
        active_endpoint = paired & (along_support >= .5) & (contrast[active] >= 2. * threshold[active])
        active_supported |= active_endpoint
        structured = np.zeros(len(points), bool)
        supported = np.zeros(len(points), bool)
        strong_endpoint = np.zeros(len(points), bool)
        structural_score = np.zeros(len(points), np.float64)
        structured[active], supported[active] = active_structured, active_supported
        strong_endpoint[active] = active_endpoint
        structural_score[active] = np.where(active_structured, along_support, 0.)

        # Texture can raise the strict gate, but cannot make supported faint
        # paint arbitrarily hard to enter. This second threshold is available
        # only with both transverse and along-line image evidence.
        structure_threshold = np.minimum(self.structure_weak_cap,
                                          np.maximum(self.weak_min_contrast,
                                                     self.structure_contrast_ratio * threshold))
        if self.background_mode == "v3":
            effective_threshold = np.where(structured, structure_threshold, threshold)
        else:
            # Capping the weak appearance gate must not erase the smooth geometric
            # penalty already used by the strong gate. Apply it after the cap so
            # weak off-centre turf receives a modest penalty, while observed paint
            # can still extend beyond an underestimated geometry band.
            effective_threshold = np.where(structured,
                structure_threshold * (1. + .35 * outside_fraction ** 2), threshold)
        effective_threshold *= np.where(interpolate(reliability) < 1, 1.1, 1.)
        # Retain the original configurable weak gate for unsupported evidence;
        # structured weak paint has its own explicit positive-contrast floor.
        weak_threshold = np.where(structured, self.weak_min_contrast,
                                  np.maximum(self.weak_min_contrast,
                                             self.weak_contrast_ratio * threshold))
        keep = background_valid & (contrast > weak_threshold)
        if occlusion_mask is not None:
            keep &= occlusion_mask[ys, xs] == 0
        # Map c == effective_threshold exactly to the public .58 entry score;
        # there is no second hidden 1.38x contrast requirement. Without observed
        # line structure, do not cold-start isolated lights or broad bright turf.
        positive_contrast = np.maximum(contrast, 0.)
        score = positive_contrast / (positive_contrast + (.42 / .58) * effective_threshold)
        score = np.where(supported, score, np.minimum(score, .40))
        confidence[ys[keep], xs[keep]] = score[keep].astype(np.float32)
        eligible[ys[keep], xs[keep]] = True
        structure[ys[keep], xs[keep]] = structural_score[keep].astype(np.float32)
        strong_p50 = strong_p95 = weak_p50 = weak_p95 = None
        if background_valid.any():
            strong_p50, strong_p95 = map(float, np.percentile(threshold[background_valid], [50, 95]))
        if active.size:
            weak_p50, weak_p95 = map(float, np.percentile(weak_threshold[active], [50, 95]))
        diagnostics.update(
            reason='ok' if keep.any() else 'insufficient_current_appearance',
            search_pixels=int(len(points)), eligible_pixels=int(np.count_nonzero(keep)),
            background_valid_fraction=float(np.mean(background_valid)),
            eligible_fraction=float(np.mean(keep)),
            valid_background_profiles=int(np.count_nonzero(profile_valid)),
            single_sided_background_profiles=int(np.count_nonzero(side_count == 1)),
            strong_eligible_pixels=int(np.count_nonzero(keep & (contrast > threshold))),
            weak_only_eligible_pixels=int(np.count_nonzero(keep & (contrast <= threshold))),
            contrast_threshold_p50=strong_p50, contrast_threshold_p95=strong_p95,
            strong_contrast_threshold_p50=strong_p50, strong_contrast_threshold_p95=strong_p95,
            weak_contrast_threshold_p50=weak_p50, weak_contrast_threshold_p95=weak_p95,
            score_entry_threshold=.58,
            max_noise_threshold=self.max_noise_threshold,
            structure_contrast_ratio=self.structure_contrast_ratio,
            structure_weak_cap=self.structure_weak_cap,
            structure_sampled_pixels=int(active.size),
            dense_side_profile_count=int(dense_count),
            exact_side_fallback_pixels=int(unresolved.size),
            strong_context_exact_pixels=int(np.count_nonzero(strong_context)),
            threshold_statistics_domain={
                'strong': 'all_background_valid_search_pixels',
                'weak_and_effective': 'background_valid_positive_unoccluded_candidates'},
            strong_endpoint_pixels=int(np.count_nonzero(keep & strong_endpoint & ~structured)),
            structure_supported_pixels=int(np.count_nonzero(keep & supported)),
            structure_strong_pixels=int(np.count_nonzero(keep & structured)),
            structure_recovered_pixels=int(np.count_nonzero(keep & (score >= .58)
                                                           & (contrast < threshold))),
            effective_threshold_p50=(float(np.median(effective_threshold[active]))
                                     if active.size else None),
            grayscale_crop_xyxy=[x0, y0, x1, y1],
        )
        return PixelEvidence(confidence, search, eligible, diagnostics, structure)
