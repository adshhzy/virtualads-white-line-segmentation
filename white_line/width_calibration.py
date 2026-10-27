"""Match-scoped, explicitly frozen width estimates from calibrated edge pairs."""
from __future__ import annotations

import copy
import math
import numpy as np

from .projected_regions import REGION_IDS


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
                 width_bounds=(.04, .18), max_relative_mad=.18):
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
        self.match_id, self.coordinate_units = match_id, coordinate_units
        self.min_frames, self.bounds = min_frames, tuple(bounds)
        self.max_relative_mad = max_relative_mad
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
        values, quality = values[good], quality[good]
        if len(values) < 2:
            return {'accepted': False, 'reason': 'insufficient_reliable_edge_pairs', 'samples': len(values)}
        median = weighted_median(values, quality)
        mad = weighted_median(np.abs(values - median), quality)
        if mad / median > self.max_relative_mad:
            return {'accepted': False, 'reason': 'inconsistent_within_frame_width', 'relative_mad': mad / median}
        record = {'width_world': median, 'quality': float(np.clip(np.mean(quality), .01, 1.)),
                  'samples': len(values), 'relative_mad': mad / median}
        self._frames[region_id][frame_key] = record
        return {'accepted': True, **record}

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
                frame_estimates=list(frames.values()))
        if missing:
            raise ValueError('Cannot freeze unobserved/unreliable lines without explicit fallback: ' + ', '.join(missing))
        self._profile = dict(schema='match-width-v1', match_id=self.match_id,
            coordinate_units=self.coordinate_units, widths_world=widths,
            widths_m=copy.deepcopy(widths) if self.coordinate_units == 'metres' else None,
            frozen=True, records=records, min_frames=self.min_frames,
            width_bounds=list(self.bounds), max_relative_mad=self.max_relative_mad)
        return self.profile

    @classmethod
    def from_profile(cls, profile):
        profile = copy.deepcopy(profile)
        if not isinstance(profile, dict) or profile.get('schema') != 'match-width-v1' or profile.get('frozen') is not True:
            raise ValueError('Expected a frozen match-width-v1 profile')
        instance = cls(profile['match_id'], coordinate_units=profile['coordinate_units'],
            min_frames=profile.get('min_frames', 3), width_bounds=profile.get('width_bounds', (.04, .18)),
            max_relative_mad=profile.get('max_relative_mad', .18))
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
