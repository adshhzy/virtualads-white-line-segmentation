"""Batched PyTorch reductions for projection-guided line voting and robust fits."""

from functools import lru_cache

import torch
from torch.nn import functional as F


_MIN_RESPONSE = .06
_RESPONSE_CAP = .9
_MIN_INLIERS = 6


@lru_cache(maxsize=16)
def _lattice(device, row_count):
    # The normalized endpoint grid and longitudinal image coordinates depend only on
    # the row bucket. Prepare once on the detector stream before CUDA Graph capture.
    endpoints = torch.arange(33, device=device, dtype=torch.float32) / 16 - 1
    a, b = endpoints.repeat_interleave(33), endpoints.repeat(33)
    rows = torch.arange(row_count, device=device)
    row_y = ((2 * rows).float() / max(1, row_count-1) - 1)[:, None]
    start = torch.stack(torch.broadcast_tensors(a[None, :], row_y), -1)
    direction = torch.stack((b-a, torch.zeros_like(a)), -1)
    return a, b, rows[None, :], start, direction


def _vote(response, plans, counts, t, valid, quarters):
    """Score all 33×33 endpoint hypotheses on the same [line, profile, offset] evidence."""
    radius = plans[:, 7:8]
    max_delta = plans[:, 4:5] * plans[:, 8:9]
    a_index, b_index, _, start_grid, direction = _lattice(response.device, response.shape[1])
    a, b = radius * a_index, radius * b_index

    # Each channel is the same piecewise-linear profile shifted by 0, -.5, or +.5
    # of a response bin. The doubled grid retains all three sets of breakpoints.
    # One built-in texture sampler handles all hypotheses and all three shifts.
    half_bins = F.interpolate(response.unsqueeze(1), size=(response.shape[1], 129),
                              mode='bilinear', align_corners=True)
    field = torch.cat((half_bins, F.pad(half_bins[..., :-1], (1, 0)),
                       F.pad(half_bins[..., 1:], (0, 1))), dim=1)
    grid = torch.addcmul(start_grid, t[:, :, None, None], direction)
    sampled = F.grid_sample(field, grid, mode='bilinear', align_corners=True)
    below = sampled[:, 1].masked_fill(grid[..., 0] < -63/64, 0)
    above = sampled[:, 2].masked_fill(grid[..., 0] > 63/64, 0)
    evidence = torch.maximum(sampled[:, 0], torch.maximum(below, above))
    supported = (evidence >= _MIN_RESPONSE) & valid.unsqueeze(2)
    clipped = evidence.clamp_max(_RESPONSE_CAP).masked_fill(~supported, 0)

    # Reduce contiguous profile quarters without materializing a candidate × offset tensor.
    sums = torch.bmm(quarters.to(response.dtype), clipped)
    means = sums / quarters.sum(2, keepdim=True).clamp_min(1)
    votes = (means.clamp_max(.45) + .35 * (means - .45).clamp_min(0)).mean(1)
    votes = votes - .006 * (a.abs() + b.abs()) / (2 * radius.clamp_min(1e-12))
    votes = votes - .004 * (b - a).abs() / max_delta.clamp_min(1e-12)
    n = supported.sum(1)
    eligible = ((n >= _MIN_INLIERS) & (n >= plans[:, 11:12] * counts[:, None]) &
                ((b - a).abs() <= max_delta))
    votes = votes.masked_fill(~eligible, -1)
    winner, index = votes.max(1, keepdim=True)
    start, end = a.gather(1, index), b.gather(1, index)
    da, db = a - start, b - end
    squared_separation = (da.square() + da * db + db.square()) / 3
    separate = squared_separation >= (radius / 8).clamp_min(2.5).square()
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


def fit_profiles(response, plans, counts):
    """Return the 12-float geometric observation ABI, with all decisions on device."""
    _, _, rows, _, _ = _lattice(response.device, response.shape[1])
    counts_col = counts[:, None]
    valid = rows < counts_col
    t = (rows.to(response.dtype) / (counts_col - 1).clamp_min(1)).clamp_max(1)
    x = t - .5
    quarter = 4 * rows // counts_col.clamp_min(1)
    quarters = valid[:, None, :] & (quarter[:, None, :] == torch.arange(4, device=response.device)[None, :, None])
    response = torch.nan_to_num(response, nan=0., posinf=0., neginf=0.).clamp(0, 1)
    center, delta, winner, ambiguous = _vote(response, plans, counts, t, valid, quarters)
    radius = plans[:, 7:8]
    length = plans[:, 4:5]
    plan_valid = (counts_col >= _MIN_INLIERS) & (counts_col <= 160) & (radius > 0) & (length > 0) & (plans[:, 8:9] > 0)
    peaks, quality = _local_peaks(response, center + delta * x, radius, valid)
    base_weight = quality.clamp_max(_RESPONSE_CAP)
    moments = torch.stack((torch.ones_like(x), x, x.square(), peaks, x * peaks), dim=2)
    solvable = torch.ones_like(plan_valid)
    for _ in range(3):
        residual = (peaks - center - delta * x).abs()
        weights = base_weight * (1.25 / residual.clamp_min(1e-6)).clamp_max(1)
        s, sx, sxx, sy, sxy = (moments * weights.unsqueeze(2)).sum(1).split(1, dim=1)
        det = s * sxx - sx.square()
        solvable = solvable & (det > 1e-8)
        center = (sxx * sy - sx * sxy) / det.clamp_min(1e-8)
        delta = (s * sxy - sx * sy) / det.clamp_min(1e-8)

    residual = peaks - center - delta * x
    inlier = (quality >= _MIN_RESPONSE) & (residual.abs() <= 2)
    weights = base_weight.masked_fill(~inlier, 0)
    count = inlier.sum(1, keepdim=True)
    s, sx, sxx = (moments[:, :, :3] * weights.unsqueeze(2)).sum(1).split(1, dim=1)
    rms = ((weights * residual.square()).sum(1, keepdim=True) / s.clamp_min(1e-12)).sqrt()
    support = count.to(response.dtype) / counts_col.clamp_min(1)
    first = torch.where(inlier, rows, response.shape[1]).amin(1, keepdim=True)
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
    blocks = (quarters & inlier[:, None, :]).any(2).sum(1, keepdim=True)
    factor = rms.square().clamp_min(.1225) * s / blocks.clamp_min(1) / determinant.clamp_min(1e-8)
    factor = factor.masked_fill(~accepted | (determinant <= 1e-8), 0)
    v00, v01, v11 = sxx * factor, -sx * factor, s * factor
    return torch.cat((start.masked_fill(~fitted, 0), end.masked_fill(~fitted, 0),
                      confidence.masked_fill(~accepted, 0), support.masked_fill(~fitted, 0),
                      rms.masked_fill(~fitted, 0), span.masked_fill(~fitted, 0),
                      count.masked_fill(~fitted, 0), status, (v00 - v01 + .25 * v11).clamp_min(0),
                      v00 - .25 * v11, (v00 + v01 + .25 * v11).clamp_min(0),
                      winner.masked_fill(~plan_valid, 0)), dim=1)
