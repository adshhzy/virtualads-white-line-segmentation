"""Frozen oracle copied verbatim from white_line/block_lsd.py at SOURCE_COMMIT.

This fixture deliberately has no dependency on repository git history at runtime.
"""
import numpy as np

SOURCE_COMMIT = 'bffc10cae862d6b4c4354a18fa03467b9b38f56c'
SOURCE_PATH = 'white_line/block_lsd.py'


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


def _robust_weighted_svd(samples, base_weights, tile_ids, robust_inlier_px):
    """Shared centre fit; identical seed/IRLS mathematics for LSD and profiles."""
    selectors = [np.ones(len(samples), dtype=bool)]
    selectors.extend(tile_ids == tile for tile in np.unique(tile_ids))
    best_score, seed_inliers = None, None
    for selected in selectors:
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
    if seed_inliers is None:
        raise ValueError('No SVD seed has sufficient consensus')
    weights = base_weights * seed_inliers
    for _ in range(4):
        center, direction = _weighted_svd(samples, weights)
        normal = np.array([-direction[1], direction[0]])
        residuals = (samples - center) @ normal
        median = float(np.median(residuals))
        sigma = max(.35, 1.4826 * float(np.median(np.abs(residuals - median))))
        weights = base_weights * np.minimum(1., 1.5 * sigma / np.maximum(.01, np.abs(residuals)))
    inliers = np.abs(residuals) <= min(robust_inlier_px, max(1.25, 3. * sigma))
    if np.count_nonzero(inliers) < 6:
        raise ValueError('insufficient robust inliers')
    center, direction = _weighted_svd(samples[inliers], weights[inliers])
    weights[~inliers] = 0.
    return center, direction, weights, inliers, int(np.count_nonzero(seed_inliers))
