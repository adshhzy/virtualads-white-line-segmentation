"""Safe full-frame ROI integration without importing legacy segment_utils.

The caller owns and reuses the detector. Returned masks are geometric 0/255
bands in each bbox's local coordinates, not compositing alpha or visible pixels.
World coordinates below use the original pitch centre as the origin, in metres.
"""

import math

import numpy as np


DEFAULT_FIELD_SEGMENTS = (
    ((0.0, -9.15, 0.0), (0.0, 9.15, 0.0)),
    ((-36.0, -7.32, 0.0), (-36.0, 7.31, 0.0)),
    ((36.0, -7.32, 0.0), (36.0, 7.31, 0.0)),
)


def get_center_vertical_white_line_mask_v3(
    frame, K, w2c, detector, *, x_expand=50, y_expand=70,
    min_depth=1e-6, line_segments_world=None,
):
    """Project pitch segments and return [{'bbox': [x0,y0,x1,y1], 'mask': ...}].

    ``detector`` must be a reusable object with detect(BGR)->uint8 0/255 mask.
    bbox right/bottom coordinates are exclusive and clipped to this frame.
    Invalid calibration arrays raise ValueError. Segments with either endpoint
    behind/too close to the camera, nonfinite projections, or empty clipped ROIs
    are skipped conservatively. This function does not estimate calibration.
    Optional line_segments_world has shape (N,2,3) in centred pitch coordinates.
    """
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3
            or min(frame.shape[:2]) == 0):
        raise ValueError("frame must be nonempty uint8 BGR with shape (H,W,3)")
    if not callable(getattr(detector, "detect", None)):
        raise ValueError("Pass a reusable detector with a detect(image_bgr) method")
    intrinsic = np.asarray(K, dtype=np.float64)
    extrinsic = np.asarray(w2c, dtype=np.float64)
    if intrinsic.shape != (3, 3) or extrinsic.shape not in ((3, 4), (4, 4)):
        raise ValueError("K must be (3,3); w2c must be (3,4) or (4,4)")
    if not np.isfinite(intrinsic).all() or not np.isfinite(extrinsic).all():
        raise ValueError("K and w2c must contain only finite numbers")
    if not math.isfinite(min_depth) or min_depth <= 0:
        raise ValueError("min_depth must be finite and > 0")
    for name, padding in (("x_expand", x_expand), ("y_expand", y_expand)):
        if isinstance(padding, bool) or not isinstance(padding, (int, np.integer)) or padding < 0:
            raise ValueError(f"{name} must be an integer >= 0")
    segments = np.asarray(DEFAULT_FIELD_SEGMENTS if line_segments_world is None
                          else line_segments_world, dtype=np.float64)
    if segments.size == 0:
        return []
    if segments.ndim != 3 or segments.shape[1:] != (2, 3):
        raise ValueError("line_segments_world must have shape (N,2,3)")

    h, w = frame.shape[:2]
    result = []
    for points in segments:
        if not np.isfinite(points).all():
            continue
        homogeneous = np.column_stack((points, np.ones(2)))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            camera = homogeneous @ extrinsic[:3].T
            projected = camera @ intrinsic.T
            if (not np.isfinite(camera).all() or not np.isfinite(projected).all()
                    or np.any(camera[:, 2] <= min_depth)
                    or np.any(np.abs(projected[:, 2]) <= min_depth)):
                continue
            pixels = projected[:, :2] / projected[:, 2:]
        if not np.isfinite(pixels).all():
            continue
        # Clip in floating point before integer conversion to avoid overflow.
        left = max(0.0, min(float(w), float(pixels[:, 0].min()) - x_expand))
        right = max(0.0, min(float(w), float(pixels[:, 0].max()) + x_expand))
        top = max(0.0, min(float(h), float(pixels[:, 1].min()) - y_expand))
        bottom = max(0.0, min(float(h), float(pixels[:, 1].max()) + y_expand))
        x0, y0, x1, y1 = math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = frame[y0:y1, x0:x1]
        mask = detector.detect(roi)
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8
                or mask.shape != roi.shape[:2]
                or not np.all((mask == 0) | (mask == 255))):
            raise ValueError("detector must return a uint8 0/255 mask matching the ROI")
        # Copy so a detector reusing an internal output buffer cannot alter old ROIs.
        result.append({"bbox": [x0, y0, x1, y1], "mask": mask.copy()})
    return result
