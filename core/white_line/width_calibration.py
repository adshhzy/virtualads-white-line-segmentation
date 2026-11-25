"""Match-scoped, explicitly frozen width estimates from calibrated edge pairs."""
from __future__ import annotations

import copy
import math
import numpy as np

from .projected_regions import REGION_IDS


def project_width_samples(width_samples, image_to_world, world_normal, *,
                          fallback_normal=None, min_width_px=2.5, min_quality=.35):
    """Inverse-project measured edge pairs with exclusive rejection counts.

    Counts refer to paired samples supplied by the observer, not to all image
    pixels or all LSD edges. The first failing gate owns each rejection. World
    bounds and within-frame dispersion remain the calibrator's separate stage.
    Pixel widths must be measured perpendicular to the supplied unit normal;
    a fallback is only for older observers that omit that field.
    """
    matrix = np.asarray(image_to_world, np.float64)
    normal = np.asarray(world_normal, np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) != 3):
        raise ValueError('image_to_world must be a finite nonsingular 3x3 matrix')
    if normal.shape != (2,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        raise ValueError('world_normal must be a finite nonzero 2-vector')
    if (not math.isfinite(min_width_px) or min_width_px <= 0
            or not math.isfinite(min_quality) or not 0 <= min_quality <= 1):
        raise ValueError('Invalid pixel-width or quality gate')
    normal = normal / np.linalg.norm(normal)
    records = list(width_samples)
    names = ('nonfinite_sample', 'pixel_width_below_min', 'quality_below_min',
             'invalid_normal', 'inverse_projection_horizon', 'nonfinite_world_width')
    rejected = dict.fromkeys(names, 0)
    values, weights, pixel_widths = [], [], []
    for sample in records:
        try:
            width, quality = float(sample['width_px']), float(sample['quality'])
            center = np.asarray(sample['position'], np.float64)
        except (KeyError, TypeError, ValueError, OverflowError):
            rejected['nonfinite_sample'] += 1
            continue
        if math.isfinite(width):
            pixel_widths.append(width)
        if (not math.isfinite(width) or not math.isfinite(quality)
                or center.shape != (2,) or not np.isfinite(center).all()):
            rejected['nonfinite_sample'] += 1
            continue
        if width < min_width_px:
            rejected['pixel_width_below_min'] += 1
            continue
        if quality < min_quality:
            rejected['quality_below_min'] += 1
            continue
        try:
            image_normal = np.asarray(sample.get('normal', fallback_normal), np.float64)
        except (TypeError, ValueError):
            image_normal = np.empty(0)
        if (image_normal.shape != (2,) or not np.isfinite(image_normal).all()
                or abs(np.linalg.norm(image_normal) - 1.) > 1e-5):
            rejected['invalid_normal'] += 1
            continue
        edges = np.stack((center - .5 * width * image_normal,
                          center + .5 * width * image_normal))
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            homogeneous = np.c_[edges, np.ones(2)] @ matrix.T
            denominators = homogeneous[:, 2]
            tolerance = 1e-10 * np.linalg.norm(matrix[2]) * np.maximum(1., np.linalg.norm(edges, axis=1))
            if (not np.isfinite(homogeneous).all() or np.any(np.abs(denominators) <= tolerance)
                    or np.signbit(denominators[0]) != np.signbit(denominators[1])):
                rejected['inverse_projection_horizon'] += 1
                continue
            world = homogeneous[:, :2] / denominators[:, None]
            world_width = float(abs((world[1] - world[0]) @ normal))
        if not math.isfinite(world_width):
            rejected['nonfinite_world_width'] += 1
            continue
        values.append(world_width)
        weights.append(quality)
    statistics = (dict(min=float(np.min(pixel_widths)), median=float(np.median(pixel_widths)),
                       max=float(np.max(pixel_widths))) if pixel_widths else None)
    diagnostics = dict(schema='width-sample-projection-v1', input_count=len(records),
        passed_count=len(values), reject_counts=rejected, rejection_counting='exclusive_first_failed_gate',
        pixel_widths_px=statistics, min_width_px=float(min_width_px), min_quality=float(min_quality))
    return values, weights, diagnostics


def weighted_median(values, weights):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    order = np.argsort(values)
    return float(values[order[np.searchsorted(np.cumsum(weights[order]), weights.sum() * .5)]])


class MatchWidthCalibrator:
    """Pool within each frame first, so dense samples are not independent frames.

    World coordinates must use the declared units. ``metres`` is a caller
    assertion, not recovered by fitting an arbitrary image homography.
    """
    def __init__(self, match_id='default', *, coordinate_units='metres', min_frames=3,
                 width_bounds=(.04, .18), max_relative_mad=.18, min_valid_sample_fraction=.5):
        if not isinstance(match_id, str) or not match_id:
            raise ValueError('A nonempty match_id is required')
        if not isinstance(coordinate_units, str) or not coordinate_units:
            raise ValueError('coordinate_units must be explicit')
        bounds = np.asarray(width_bounds, float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
            raise ValueError('Invalid world width bounds')
        if isinstance(min_frames, bool) or not isinstance(min_frames, int) or min_frames < 2:
            raise ValueError('min_frames must be an integer >=2')
        if not math.isfinite(max_relative_mad) or not 0 < max_relative_mad < 1:
            raise ValueError('Invalid width dispersion bound')
        if not math.isfinite(min_valid_sample_fraction) or not 0 <= min_valid_sample_fraction <= 1:
            raise ValueError('min_valid_sample_fraction must be in [0,1]')
        self.match_id, self.coordinate_units = match_id, coordinate_units
        self.min_frames, self.bounds = min_frames, tuple(bounds)
        self.max_relative_mad = max_relative_mad
        self.min_valid_sample_fraction = float(min_valid_sample_fraction)
        self._frames = {key: {} for key in REGION_IDS}
        self._profile = None

    @property
    def frozen(self):
        return self._profile is not None

    @property
    def profile(self):
        return copy.deepcopy(self._profile)

    def add_frame(self, region_id, frame_key, widths_world, weights=None):
        if self.frozen:
            raise RuntimeError('Match widths are frozen; start a new calibrator to recalibrate')
        if region_id not in self._frames:
            raise ValueError('Unknown physical line')
        if frame_key in self._frames[region_id]:
            raise ValueError('Repeated frame cannot increase warmup confidence')
        values = np.asarray(widths_world, float)
        quality = np.ones_like(values) if weights is None else np.asarray(weights, float)
        if values.ndim != 1 or quality.shape != values.shape or not np.isfinite(quality).all():
            raise ValueError('Invalid width samples/weights')
        good = np.isfinite(values) & (values >= self.bounds[0]) & (values <= self.bounds[1]) & (quality > 0)
        # The denominator is the finite inverse-projected sample collection,
        # before world-bound/weight filtering. NaNs are reported separately and
        # cannot make a usable sample population look artificially sparse.
        finite = np.isfinite(values)
        below = finite & (values < self.bounds[0])
        above = finite & (values > self.bounds[1])
        weight_bad = finite & ~below & ~above & (quality <= 0)
        finite_values = values[finite]
        fraction = float(np.count_nonzero(good) / len(finite_values)) if len(finite_values) else None
        sample_counts = dict(input_count=len(values), passed_count=int(np.count_nonzero(good)),
            finite_input_count=len(finite_values), valid_sample_fraction=fraction,
            min_valid_sample_fraction=self.min_valid_sample_fraction,
            pre_bounds_statistics=(dict(min=float(np.min(finite_values)),
                median=float(np.median(finite_values)), max=float(np.max(finite_values))) if len(finite_values) else None),
            reject_counts=dict(nonfinite=int(np.count_nonzero(~finite)),
                below_bounds=int(np.count_nonzero(below)), above_bounds=int(np.count_nonzero(above)),
                nonpositive_weight=int(np.count_nonzero(weight_bad))),
            rejection_counting='exclusive_first_failed_gate')
        values, quality = values[good], quality[good]
        if fraction is not None and fraction < self.min_valid_sample_fraction:
            return {'accepted': False, 'reason': 'excessive_rejected_world_samples', 'samples': len(values),
                    'world_sample_counts': sample_counts, 'frame_gate': 'valid_sample_fraction_below_min'}
        if len(values) < 2:
            return {'accepted': False, 'reason': 'insufficient_reliable_edge_pairs', 'samples': len(values),
                    'world_sample_counts': sample_counts, 'frame_gate': 'insufficient_edge_pairs'}
        median = weighted_median(values, quality)
        mad = weighted_median(np.abs(values - median), quality)
        if mad / median > self.max_relative_mad:
            return {'accepted': False, 'reason': 'inconsistent_within_frame_width', 'relative_mad': mad / median,
                    'world_sample_counts': sample_counts, 'frame_gate': 'relative_mad_exceeded'}
        record = {'width_world': median, 'quality': float(np.clip(np.mean(quality), .01, 1.)),
                  'samples': len(values), 'relative_mad': mad / median,
                  'valid_sample_fraction': fraction,
                  'pre_bounds_statistics': sample_counts['pre_bounds_statistics']}
        self._frames[region_id][frame_key] = record
        return {'accepted': True, **record, 'world_sample_counts': sample_counts, 'frame_gate': 'accepted'}

    def freeze(self, fallback_widths=None):
        if self.frozen:
            return self.profile
        if fallback_widths is not None:
            if np.isscalar(fallback_widths):
                fallback_widths = dict.fromkeys(REGION_IDS, float(fallback_widths))
            if not isinstance(fallback_widths, dict) or not set(fallback_widths).issubset(REGION_IDS):
                raise ValueError('fallback_widths must be a scalar or fixed-region mapping')
            if any(not math.isfinite(v) or not self.bounds[0] <= v <= self.bounds[1]
                   for v in fallback_widths.values()):
                raise ValueError('Fallback width outside permitted world bounds')
        widths, records, missing = {}, {}, []
        for key, frames in self._frames.items():
            values = np.array([row['width_world'] for row in frames.values()])
            weights = np.array([row['quality'] for row in frames.values()])
            median = weighted_median(values, weights) if len(values) else None
            mad = weighted_median(np.abs(values - median), weights) if len(values) else None
            ok = len(values) >= self.min_frames and mad / median <= self.max_relative_mad
            source = 'estimated' if ok else 'explicit_fallback'
            if not ok and (fallback_widths is None or key not in fallback_widths):
                missing.append(key)
                continue
            widths[key] = median if ok else float(fallback_widths[key])
            records[key] = dict(source=source, accepted_frames=len(values),
                accepted_edge_pairs=sum(row['samples'] for row in frames.values()),
                observed_median=median, relative_mad=None if mad is None else mad / median,
                reason='stable_multiframe_edge_pairs' if ok else 'insufficient_or_inconsistent_warmup',
                freeze_reason=('stable_multiframe_edge_pairs' if ok else 'zero_valid_frames' if not len(values)
                    else 'insufficient_independent_frames' if len(values) < self.min_frames
                    else 'inconsistent_across_frames'),
                frame_estimates=list(frames.values()))
        if missing:
            raise ValueError('Cannot freeze unobserved/unreliable lines without explicit fallback: ' + ', '.join(missing))
        self._profile = dict(schema='match-width-v1', match_id=self.match_id,
            coordinate_units=self.coordinate_units, widths_world=widths,
            widths_m=copy.deepcopy(widths) if self.coordinate_units == 'metres' else None,
            frozen=True, records=records, min_frames=self.min_frames,
            width_bounds=list(self.bounds), max_relative_mad=self.max_relative_mad,
            min_valid_sample_fraction=self.min_valid_sample_fraction)
        return self.profile

    @classmethod
    def from_profile(cls, profile):
        profile = copy.deepcopy(profile)
        if not isinstance(profile, dict) or profile.get('schema') != 'match-width-v1' or profile.get('frozen') is not True:
            raise ValueError('Expected a frozen match-width-v1 profile')
        instance = cls(profile['match_id'], coordinate_units=profile['coordinate_units'],
            min_frames=profile.get('min_frames', 3), width_bounds=profile.get('width_bounds', (.04, .18)),
            max_relative_mad=profile.get('max_relative_mad', .18),
            min_valid_sample_fraction=profile.get('min_valid_sample_fraction', .5))
        widths = profile.get('widths_world', {})
        if set(widths) != set(REGION_IDS) or any(not math.isfinite(v) or
                not instance.bounds[0] <= v <= instance.bounds[1] for v in widths.values()):
            raise ValueError('Profile requires three finite world widths')
        if set(profile.get('records', {})) != set(REGION_IDS):
            raise ValueError('Profile requires per-line provenance')
        if any(row.get('source') not in ('estimated', 'explicit_fallback') for row in profile['records'].values()):
            raise ValueError('Profile width provenance is invalid')
        profile['widths_m'] = copy.deepcopy(widths) if instance.coordinate_units == 'metres' else None
        instance._profile = profile
        return instance
