"""Stateless current-pixel evidence with a soft geometric prior.

Scores are uncalibrated appearance evidence, not semantic paint probabilities
or alpha. Geometry bounds a finite search neighbourhood but does not clip the
output to the narrow predicted band. Caller-supplied occlusion masks use nonzero
for excluded pixels, including background samples and interpolation footprints.
Eligibility uses a weaker positive-contrast gate for bounded temporal retention;
the score itself always uses the unchanged strong contrast threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .observations import LineGeometry, clip_geometry


@dataclass
class PixelEvidence:
    confidence: np.ndarray  # float32 HxW in [0, 1], uncalibrated
    search_mask: np.ndarray  # uint8 HxW, 0/255
    eligible: np.ndarray  # bool HxW: current appearance/background/occlusion gate
    diagnostics: dict


def _masked_median(values, valid):
    """Small fixed-size row medians without all-NaN warnings or Python loops."""
    count = np.sum(valid, axis=-1)
    ordered = np.sort(np.where(valid, values, np.inf), axis=-1)
    low = np.maximum(0, (count - 1) // 2)[..., None]
    high = np.maximum(0, count // 2)[..., None]
    median = .5 * (np.take_along_axis(ordered, low, axis=-1)[..., 0]
                   + np.take_along_axis(ordered, high, axis=-1)[..., 0])
    return np.where(count > 0, median, 0.), count


class SoftVisibilityEstimator:
    def __init__(self, search_margin_px=6., max_search_margin_px=32.,
                 uncertainty_gain=2., n_profiles=64, background_samples=4,
                 background_step_px=2., background_guard_px=2.,
                 min_background_samples=4, min_contrast=8., noise_gain=2.,
                 weak_contrast_ratio=.6, weak_min_contrast=4.2):
        positive = (search_margin_px, max_search_margin_px, background_step_px,
                    background_guard_px, min_contrast, noise_gain, weak_min_contrast)
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError('Spatial evidence scales must be finite and positive')
        if (not math.isfinite(uncertainty_gain) or uncertainty_gain < 0
                or max_search_margin_px < search_margin_px):
            raise ValueError('Invalid uncertainty/search bounds')
        if (not math.isfinite(weak_contrast_ratio) or not 0 < weak_contrast_ratio <= 1
                or weak_min_contrast > min_contrast):
            raise ValueError('Weak contrast gate must be positive and no stronger than the strong gate')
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
                   + self.background_step_px * (self.background_samples - 1)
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
        empty = np.zeros(shape, np.uint8)
        margin = min(self.max_search_margin_px,
                     self.search_margin_px + self.uncertainty_gain * uncertainty_px)
        diagnostics = dict(score_is_calibrated_probability=False,
                           semantics='current_local_appearance_not_semantic_segmentation',
                           search_margin_px=float(margin), search_pixels=0,
                           background_valid_fraction=0., eligible_fraction=0.,
                           weak_contrast_ratio=self.weak_contrast_ratio,
                           weak_min_contrast=self.weak_min_contrast,
                           background_profile_count=self.n_profiles)
        if geometry is None:
            diagnostics['reason'] = 'no_geometry'
            return PixelEvidence(confidence, empty, eligible, diagnostics)
        if not isinstance(geometry, LineGeometry):
            raise ValueError('geometry must be a LineGeometry or None')
        line = clip_geometry(geometry, shape)
        if line is None:
            diagnostics['reason'] = 'centreline_outside_image'
            return PixelEvidence(confidence, empty, eligible, diagnostics)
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
            return PixelEvidence(confidence, search, eligible, diagnostics)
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
        thresholds = np.maximum(self.min_contrast, self.noise_gain * noise) + .1 * disagreement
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
        threshold *= 1. + .65 * outside_fraction ** 2
        geometry_weight = 1. - .22 * outside_fraction ** 2
        weak_threshold = np.maximum(self.weak_min_contrast, self.weak_contrast_ratio * threshold)
        keep = background_valid & (contrast > weak_threshold)
        if occlusion_mask is not None:
            keep &= occlusion_mask[ys, xs] == 0
        # Strong actual pixels can reach >=.58 even at the expanded boundary:
        # geometry weight bottoms at .78 (.702 with only one valid side).
        # Keep the strong threshold mapped to .5. Weak eligibility only makes
        # positive current evidence available for bounded history retention;
        # it cannot create new cold-start pixels at the .58 on threshold.
        # This is an evidence score, not a calibrated posterior probability.
        positive_contrast = np.maximum(contrast, 0.)
        appearance = positive_contrast / (positive_contrast + threshold)
        score = appearance * geometry_weight * interpolate(reliability)
        confidence[ys[keep], xs[keep]] = score[keep].astype(np.float32)
        eligible[ys[keep], xs[keep]] = True
        strong_p50 = strong_p95 = weak_p50 = weak_p95 = None
        if background_valid.any():
            strong_p50, strong_p95 = map(float, np.percentile(threshold[background_valid], [50, 95]))
            weak_p50, weak_p95 = map(float, np.percentile(weak_threshold[background_valid], [50, 95]))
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
            grayscale_crop_xyxy=[x0, y0, x1, y1],
        )
        return PixelEvidence(confidence, search, eligible, diagnostics)
