"""Camera-cut heuristics and motion validation for legacy mask tracking."""
import cv2
import numpy as np


def validate_homography(matrix):
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise ValueError("motion_h must be a finite 3x3 previous-to-current matrix")
    scale = float(np.max(np.abs(value)))
    if scale == 0:
        raise ValueError("motion_h must be nonsingular")
    value = value / scale
    if abs(float(np.linalg.det(value))) < 1e-12:
        raise ValueError("motion_h must be nonsingular")
    return value / value[2, 2] if abs(value[2, 2]) > 1e-12 else value


def scene_cut_evidence(previous, current, motion=None):
    """Conservative cut cue, not a certified shot detector.

Strong color+structure discontinuity resets immediately. With failed motion,
very large structural change also resets. Same-colored cuts can still escape
this lightweight heuristic; caller force_cut/camera metadata takes precedence.
"""
    size = (96, 54)
    old = cv2.resize(previous, size, interpolation=cv2.INTER_AREA)
    new = cv2.resize(current, size, interpolation=cv2.INTER_AREA)
    old_gray = cv2.cvtColor(old, cv2.COLOR_BGR2GRAY).astype(np.float32)
    new_gray = cv2.cvtColor(new, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = np.ones((size[1], size[0]), dtype=bool)
    if motion is not None:
        height, width = previous.shape[:2]
        resize = np.diag([size[0] / width, size[1] / height, 1.])
        small_h = resize @ motion @ np.linalg.inv(resize)
        old_gray = cv2.warpPerspective(old_gray, small_h, size)
        valid = cv2.warpPerspective(np.ones(valid.shape, np.uint8), small_h,
                                    size, flags=cv2.INTER_NEAREST) != 0
    if valid.mean() < .35:
        return False, {"reason": "insufficient_overlap", "overlap": float(valid.mean())}
    # Remove global exposure offset, while preserving local structural changes.
    difference = new_gray[valid] - old_gray[valid]
    structure = float(np.mean(np.abs(difference - np.median(difference))) / 255.)
    histograms = []
    for image in (old, new):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
        histograms.append(hist / max(float(hist.sum()), 1.))
    color = float(cv2.compareHist(*histograms, cv2.HISTCMP_BHATTACHARYYA))
    cut = (color > .72 and structure > .10) or (motion is None and structure > .28)
    return bool(cut), {"structure_error": structure, "color_distance": color,
                       "overlap": float(valid.mean()), "heuristic": True}
