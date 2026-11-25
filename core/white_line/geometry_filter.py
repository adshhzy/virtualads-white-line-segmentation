"""Motion-aligned two-anchor line filtering with explicit measurement noise.

Covariances are engineering uncertainty estimates, not calibrated probabilities.
The filter owns no state; the caller commits geometry and covariance atomically.
"""
from __future__ import annotations

import math
import numpy as np

from .observations import LineGeometry
from .projected_regions import _clip_segment


def _offsets(line, anchors, normal):
    denominator = float(line.normal @ normal)
    if abs(denominator) < .5:
        raise ValueError('Inconsistent line direction')
    return -((anchors - line.p0) @ line.normal) / denominator


def _covariance(value, floor=1e-5, ceiling=1024.):
    matrix = np.asarray(value, float)
    if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
        raise ValueError('Expected finite 2x2 covariance')
    eigenvalues, vectors = np.linalg.eigh((matrix + matrix.T) * .5)
    return (vectors * np.clip(eigenvalues, floor, ceiling)) @ vectors.T


def observation_covariance(observed, prior, anchors):
    information = observed.diagnostics.get('uncertainty', {})
    if information.get('available'):
        source = np.asarray(information.get('visible_anchors'), float)
        covariance = _covariance(information.get('anchor_covariance_px2'))
        if source.shape != (2, 2) or not np.isfinite(source).all():
            raise ValueError('Invalid observation covariance anchors')
        along = (source - prior.p0) @ prior.direction
        if abs(along[1] - along[0]) < 1.:
            raise ValueError('Degenerate observation covariance support')
        fraction = ((anchors - prior.p0) @ prior.direction - along[0]) / (along[1] - along[0])
        transfer = np.stack((1 - fraction, fraction), axis=1)
        covariance = transfer @ covariance @ transfer.T
        origin = 'independent_spatial_support'
    else:
        residual = max(.2, float(observed.residual_px or .2))
        scale = residual / max(.2, observed.confidence)
        covariance, origin = np.eye(2) * scale**2, 'conservative_quality_fallback'
    # A subpixel floor prevents abundant correlated samples from claiming an
    # exact image measurement. Confidence remains an empirical quality score.
    return _covariance(covariance + np.eye(2) * .12**2), origin


def predict_covariance(old, old_covariance, motion, anchors, normal, old_normal=None):
    epsilon = .01
    basis = old.normal if old_normal is None else np.asarray(old_normal, float)
    if basis.shape != (2,) or not np.isfinite(basis).all() or not np.isclose(np.linalg.norm(basis), 1.):
        raise ValueError('Invalid stored covariance normal')
    columns = []
    for index in range(2):
        plus = np.stack((old.p0, old.p1)).copy()
        minus = plus.copy()
        plus[index] += epsilon * basis
        minus[index] -= epsilon * basis
        upper = LineGeometry(*plus, old.width0, old.width1).transformed(motion)
        lower = LineGeometry(*minus, old.width0, old.width1).transformed(motion)
        columns.append((_offsets(upper, anchors, normal) - _offsets(lower, anchors, normal)) / (2 * epsilon))
    jacobian = np.stack(columns, axis=1)
    return _covariance(jacobian @ _covariance(old_covariance) @ jacobian.T)


def adaptive_track(prior, observed, old, motion, dt_ms, shape, *, old_covariance=None,
                   old_covariance_normal=None,
                   observation_age_ms=None, max_offset_px=16., hold_ms=250.,
                   fallback_tau_ms=200., motion_quality=1., process_std_px=.02,
                   innovation_limit=25.):
    anchors = _clip_segment(np.stack((prior.p0, prior.p1)), 0, 0, shape[1]-1, shape[0]-1)
    detail = dict(observation_used=False, history_used=False, observation_age_ms=observation_age_ms,
                  holding_missing_observation=False, tracking_mode='adaptive',
                  uncertainty_semantics='engineering_estimate_not_probability')
    if anchors is None or np.linalg.norm(anchors[1]-anchors[0]) < 2:
        return prior, {**detail, 'reason': 'insufficient_visible_parent',
                       'anchor_covariance_px2': (np.eye(2)*16).tolist(),
                       'covariance_normal': prior.normal.tolist()}
    estimate = np.zeros(2)
    covariance = np.eye(2) * 16.
    if old is not None and motion is not None:
        try:
            predicted = old.transformed(motion).aligned_to(prior)
            offsets = _offsets(predicted, anchors, prior.normal)
            if np.max(np.abs(offsets)) > max(20., 4 * prior.width):
                raise ValueError('large_projection_motion_disagreement')
            propagated = predict_covariance(old, np.eye(2)*4 if old_covariance is None else old_covariance,
                                              motion, anchors, prior.normal, old_covariance_normal)
            quality = float(np.clip(motion_quality, 0., 1.))
            noise = process_std_px**2 * max(dt_ms / (1000./30), .01) * (1 + 4*(1-quality))
            covariance = _covariance(propagated + np.eye(2)*noise)
            estimate = offsets
            detail['history_used'] = True
        except (ValueError, np.linalg.LinAlgError) as error:
            detail['history_rejected'] = str(error)
    usable = observed is not None and observed.geometry is not None and observed.confidence >= .15
    if usable:
        try:
            measurement = _offsets(observed.geometry, anchors, prior.normal)
            if np.max(np.abs(measurement)) > max_offset_px*1.5:
                raise ValueError('observation_outside_search_domain')
            noise, origin = observation_covariance(observed, prior, anchors)
            innovation = measurement-estimate
            innovation_covariance = covariance+noise
            distance = float(innovation @ np.linalg.solve(innovation_covariance, innovation))
            detail.update(innovation_mahalanobis_squared=distance, measurement_covariance_source=origin,
                          measurement_covariance_px2=noise.tolist())
            if detail['history_used'] and distance > innovation_limit:
                detail['observation_rejected'] = 'inconsistent_motion_aligned_innovation'
                # Permit recovery from a persistent true change instead of
                # treating a formerly precise estimate as permanently exact.
                covariance = _covariance(covariance*1.4 + np.eye(2)*process_std_px**2)
            else:
                gain = np.linalg.solve(innovation_covariance.T, covariance.T).T
                estimate += gain @ innovation
                remainder = np.eye(2)-gain
                covariance = _covariance(remainder @ covariance @ remainder.T + gain @ noise @ gain.T)
                detail.update(observation_used=True, observation_age_ms=0.,
                              measurement_gain=gain.tolist(), tracking_state='tracking')
        except (ValueError, np.linalg.LinAlgError) as error:
            detail['observation_rejected'] = str(error)
    if not detail['observation_used']:
        holding = (detail['history_used'] and observation_age_ms is not None and hold_ms > 0
                   and observation_age_ms <= hold_ms)
        if holding:
            detail.update(holding_missing_observation=True, tracking_state='coasting')
        elif detail['history_used']:
            gain = 1-math.exp(-dt_ms/fallback_tau_ms)
            estimate *= 1-gain
            covariance = _covariance(covariance+np.eye(2)*gain)
            detail.update(tracking_state='projection_fallback', projection_return_weight=gain)
        else:
            detail['tracking_state'] = 'acquiring'
    estimate = np.clip(estimate, -max_offset_px, max_offset_px)
    stable = LineGeometry(*(anchors + estimate[:, None]*prior.normal), prior.width0, prior.width1)
    detail.update(anchor_covariance_px2=covariance.tolist(), anchor_normal_offsets_px=estimate.tolist(),
                  covariance_normal=prior.normal.tolist())
    return stable, detail
