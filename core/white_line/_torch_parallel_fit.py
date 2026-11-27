"""Batched PyTorch reductions for projection-guided line voting and robust fits."""

from functools import lru_cache

import torch
from torch.nn import functional as F


_MIN_RESPONSE = .06
_RESPONSE_CAP = .9
_MIN_INLIERS = 6
_MAX_PROFILES = 160
_ENDPOINT_STEPS = 16
_QUARTERS = 4


@lru_cache(maxsize=8)
def _vote_constants(device):
    """Geometry shared by all 33 x 33 hypotheses, including runner-up exclusion."""
    axis = torch.arange(-_ENDPOINT_STEPS, _ENDPOINT_STEPS+1, device=device, dtype=torch.int16)
    a, b = axis.repeat_interleave(len(axis)), axis.repeat(len(axis))
    da, db = a[:, None] - a, b[:, None] - b
    # This quadratic numerator fits in int16 (maximum 3072), using 2.3 MiB/device.
    distance = da.square() + da * db + db.square()
    a, b = a.float()/_ENDPOINT_STEPS, b.float()/_ENDPOINT_STEPS
    direction = torch.stack((b-a, torch.zeros_like(a)), -1)
    return a, b, direction, .003*(a.abs()+b.abs()), distance


@lru_cache(maxsize=16)
def _row_constants(device, row_count):
    """Longitudinal geometry for each supported number of active profiles."""
    row = torch.arange(row_count, device=device)
    count = torch.arange(_MAX_PROFILES+1, device=device)[:, None]
    t = (row.float() / (count-1).clamp_min(1)).clamp_max(1)
    x = t-.5
    valid = row < count
    ids = _QUARTERS*row//count.clamp_min(1)
    quarters = (ids[:, None, :] == torch.arange(_QUARTERS, device=device)[None, :, None]) & valid[:, None, :]
    table = torch.cat((torch.stack((t, x, x.square(), valid), 1), quarters), 1)
    a = _vote_constants(device)[0]
    row_y = ((2 * row).float() / max(1, row_count-1) - 1)[:, None]
    start = torch.stack(torch.broadcast_tensors(a[None, :], row_y), -1)
    return row[None, :], table, quarters.sum(2, keepdim=True).clamp_min(1).float(), start


def _vote(response, plans, counts, t, valid, quarters, divisors, start_grid, envelope=False):
    """Score all 33×33 endpoint hypotheses on the same [line, profile, offset] evidence."""
    radius = plans[:, 7:8]
    max_delta = plans[:, 4:5] * plans[:, 8:9]
    ai, bi, direction, prior_penalty, lattice_distance = _vote_constants(response.device)

    grid = torch.addcmul(start_grid, t[:, :, None, None], direction)
    if envelope:
        # Tabulate the maximum of the three probe responses at 1/8-bin intervals.
        # Interpolation across a crossing can differ from taking the maximum last.
        fine = F.interpolate(response[:, None], size=(response.shape[1], 513), mode='bilinear', align_corners=True)
        strongest = torch.maximum(fine, torch.maximum(F.pad(fine[..., :-4], (4, 0)),
                                                      F.pad(fine[..., 4:], (0, 4))))
        evidence = F.grid_sample(strongest, grid, mode='bilinear', align_corners=True)[:, 0]
    else:
        # The serial baseline interpolates each shifted profile before taking the maximum.
        half_bins = F.interpolate(response.unsqueeze(1), size=(response.shape[1], 129),
                                  mode='bilinear', align_corners=True)
        field = torch.cat((half_bins, F.pad(half_bins[..., :-1], (1, 0)),
                           F.pad(half_bins[..., 1:], (0, 1))), dim=1)
        sampled = F.grid_sample(field, grid, mode='bilinear', align_corners=True)
        below = sampled[:, 1].masked_fill(grid[..., 0] < -63/64, 0)
        above = sampled[:, 2].masked_fill(grid[..., 0] > 63/64, 0)
        evidence = torch.maximum(sampled[:, 0], torch.maximum(below, above))
    supported = (evidence >= _MIN_RESPONSE) & valid.unsqueeze(2)
    clipped = evidence.clamp_max_(_RESPONSE_CAP).masked_fill_(~supported, 0)

    # Reduce contiguous profile quarters without materializing a candidate × offset tensor.
    sums = torch.bmm(quarters, clipped)
    means = sums / divisors
    votes = (means.clamp_max(.45) + .35*(means-.45).clamp_min(0)).mean(1) - prior_penalty
    a, b = radius * ai, radius * bi
    absolute_angle = (b-a).abs()
    votes = votes - .004 * absolute_angle / max_delta.clamp_min(1e-12)
    n = supported.sum(1, dtype=torch.int32)
    eligible = ((n >= (plans[:, 11:12] * counts[:, None]).clamp_min(_MIN_INLIERS)) &
                (absolute_angle <= max_delta))
    votes = votes.masked_fill(~eligible, -1)
    winner, index = votes.max(1, keepdim=True)
    start, end = a.gather(1, index), b.gather(1, index)
    distance = lattice_distance.index_select(0, index.flatten())
    separation = (radius / 8).clamp_min(2.5)
    separate = distance * radius.square() >= (3*_ENDPOINT_STEPS**2) * separation.square()
    second = votes.masked_fill(~separate, -1).amax(1, keepdim=True)
    return (start + end) * .5, end - start, winner, second >= .97 * winner


def _local_peaks(response, prediction, radius, valid):
    step = radius / 32
    search = (2 * step).clamp_min(1.5)
    normal = torch.arange(65, device=response.device, dtype=response.dtype)
    normal = -radius + step * normal
    distance = (normal.unsqueeze(1) - prediction.unsqueeze(2)).abs()
    # Exclude the first and last bins, since subpixel interpolation needs both neighbours.
    distances = distance[:, :, 1:-1]
    interior = response[:, :, 1:-1]
    allowed = (interior >= _MIN_RESPONSE) & (distances <= search.unsqueeze(2))
    scores = (interior - .02 * distances / search.unsqueeze(2)).masked_fill(~allowed, -1)
    score, index = scores.max(2, keepdim=True)
    left = response.gather(2, index).squeeze(2)
    peak = response.gather(2, index + 1).squeeze(2)
    right = response.gather(2, index + 2).squeeze(2)
    curvature = left - 2 * peak + right
    shift = (.5 * (left - right) / curvature.clamp_max(-1e-5)).clamp(-.5, .5)
    shift = shift.masked_fill(curvature >= -1e-5, 0)
    observed = -radius + step * (index.squeeze(2) + 1 + shift)
    quality = peak.masked_fill(~valid | (score.squeeze(2) < 0), 0)
    return observed, quality


def fit_profiles(response, plans, counts, *, bounded_response=False, include_middle_support=False,
                 include_profile_support=False, fixed_rows=None, envelope=False):
    """Return the observation and, when requested, a count of central inliers."""
    row_count = response.shape[1] if fixed_rows is None else fixed_rows
    rows, table, divisors, start_grid = _row_constants(response.device, row_count)
    counts_col = counts[:, None]
    index = counts.clamp(0, _MAX_PROFILES)
    row_data = table.index_select(0, index)
    t, x, xx, valid_float = row_data[:, :4].unbind(1)
    valid = valid_float.bool()
    quarters = row_data[:, 4:]
    if not bounded_response:
        response = torch.nan_to_num(response, nan=0., posinf=0., neginf=0.).clamp(0, 1)
    center, delta, winner, ambiguous = _vote(response, plans, counts, t, valid, quarters,
                                             divisors.index_select(0, index), start_grid, envelope)
    radius = plans[:, 7:8]
    length = plans[:, 4:5]
    plan_valid = (counts_col >= _MIN_INLIERS) & (counts_col <= _MAX_PROFILES) & (radius > 0) & (length > 0) & (plans[:, 8:9] > 0)
    peaks, quality = _local_peaks(response, center + delta * x, radius, valid)
    base_weight = quality.clamp_max(_RESPONSE_CAP)
    ones = torch.ones_like(x)
    moments = torch.stack((ones, x, peaks, x, xx, x*peaks), dim=2)
    final_moments = torch.stack((ones, x, xx), dim=2)
    solvable = torch.ones_like(plan_valid)
    for _ in range(3):
        residual = (peaks - center - delta*x).abs()
        weights = base_weight * (1.25 / residual.clamp_min(1.25))
        # The cross product of [s, sx, sy] and [sx, sxx, sxy] supplies both
        # negated Cramer numerators and the determinant in one native operation.
        matrix = (moments * weights.unsqueeze(2)).sum(1).reshape(-1, 2, 3)
        products = torch.linalg.cross(matrix[:, 0], matrix[:, 1], dim=1)
        det = products[:, 2:]
        solvable = solvable & (det > 1e-8)
        center, delta = (products[:, :2] / -det.clamp_min(1e-8)).split(1, 1)

    residual = peaks - center - delta * x
    inlier = (quality >= _MIN_RESPONSE) & (residual.abs() <= 2)
    weights = base_weight.masked_fill(~inlier, 0)
    count = inlier.sum(1, keepdim=True)
    s, sx, sxx = (final_moments * weights.unsqueeze(2)).sum(1).split(1, dim=1)
    rms = ((weights * residual.square()).sum(1, keepdim=True) / s.clamp_min(1e-12)).sqrt()
    support = count.to(response.dtype) / counts_col.clamp_min(1)
    first = torch.where(inlier, rows, row_count).amin(1, keepdim=True)
    last = torch.where(inlier, rows, -1).amax(1, keepdim=True)
    span = (last - first).clamp_min(0) * length / (counts_col - 1).clamp_min(1)
    start, end = center - .5 * delta, center + .5 * delta
    mean = quality.masked_fill(~inlier, 0).sum(1, keepdim=True) / count.clamp_min(1)
    confidence = (mean / (mean + .2) * (span / length.clamp_min(1e-12)).clamp_max(1).sqrt() *
                  (support / .5).clamp_max(1) * (-rms / 2).exp())

    # Match early-return statuses and zero unused ABI fields for rejected observations.
    voted = plan_valid & (winner > 0)
    fitted = voted & ~ambiguous & solvable
    enough = (count >= _MIN_INLIERS) & (support >= plans[:, 11:12]) & (span >= plans[:, 10:11])
    bounds = ((torch.maximum(start.abs(), end.abs()) <= radius) &
              (delta.abs() <= length * plans[:, 8:9]))
    accepted = fitted & enough & bounds & (confidence >= .15)
    status = torch.ones_like(center).masked_fill(accepted, 0)
    status = status.masked_fill(fitted & enough & ~bounds, 3)
    status = status.masked_fill(voted & ~ambiguous & ~solvable, 4).masked_fill(voted & ambiguous, 2)

    determinant = s * sxx - sx.square()
    blocks = (quarters.bool() & inlier[:, None, :]).any(2).sum(1, keepdim=True)
    factor = rms.square().clamp_min(.1225) * s / blocks.clamp_min(1) / determinant.clamp_min(1e-8)
    factor = factor.masked_fill(~accepted | (determinant <= 1e-8), 0)
    v00, v01, v11 = sxx * factor, -sx * factor, s * factor
    fit_data = torch.cat((start, end, support, rms, span, count), dim=1).masked_fill_(~fitted, 0)
    fields = (fit_data[:, :2], confidence.masked_fill(~accepted, 0),
              fit_data[:, 2:], status, (v00 - v01 + .25 * v11).clamp_min(0),
              v00 - .25 * v11, (v00 + v01 + .25 * v11).clamp_min(0),
              winner.masked_fill(~plan_valid, 0))
    if include_middle_support:
        # Use the interval with measured support, including for partially offscreen lines.
        span_rows = last - first
        middle = inlier & (3 * (rows-first) >= span_rows) & (3 * (last-rows) >= span_rows)
        fields += (middle.sum(1, keepdim=True),)
    if include_profile_support:
        # Return the support of each sampled cross-section in the same graph readback.
        fields += (F.pad(inlier, (0, _MAX_PROFILES - inlier.shape[1])),)
    return torch.cat(fields, dim=1)
