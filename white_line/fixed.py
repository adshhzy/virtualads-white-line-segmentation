"""Stage-one detector fixes, separate from the immutable baseline algorithm.

The output remains a geometric line band, not visible-pixel segmentation. The
default LSD refinement is deliberately STD; choose ADV to compare against the
baseline's refinement or NONE for a separate quality/performance experiment.
"""

import cv2
import numpy as np

from .baseline import BaselineDetector, _CompatibleDetector, normalize_segments


FIXED_VERSION = "stage1-v1"
LSD_REFINEMENTS = {
    "NONE": cv2.LSD_REFINE_NONE,
    "STD": cv2.LSD_REFINE_STD,
    "ADV": cv2.LSD_REFINE_ADV,
}


def _refinement_name(value):
    if isinstance(value, str):
        name = value.upper()
        if name in LSD_REFINEMENTS:
            return name
    elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        for name, mode in LSD_REFINEMENTS.items():
            if value == mode:
                return name
    raise ValueError("lsd_refine must be NONE, STD, ADV, or the matching OpenCV integer")


class _FixedCore(_CompatibleDetector):
    def __init__(self, *, lsd_refine="STD", use_hough_fallback=True, **parameters):
        self.lsd_refine = _refinement_name(lsd_refine)
        super().__init__(use_hough_fallback=use_hough_fallback, **parameters)
        self.line_segment_detector = cv2.createLineSegmentDetector(
            refine=LSD_REFINEMENTS[self.lsd_refine], sigma_scale=0.4,
            scale=0.7, ang_th=30,
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._field_close_kernel = np.ones((10, 10), np.uint8)

    def _upscale(self, image_bgr, min_short_edge):
        if not self.use_upscale:
            return image_bgr, 1.0
        return super()._upscale(image_bgr, min_short_edge)

    def _preprocess_gray(self, image_bgr):
        return self._clahe.apply(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))

    def _soccer_field_segmentation(self, image_bgr):
        # Gaussian blur is channel independent: BGR->RGB->HSV is unnecessary.
        blurred = cv2.GaussianBlur(image_bgr, (9, 9), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.field_lower_hsv_inside, self.field_upper_hsv_inside)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._field_close_kernel)

    def _filter_segments(self, lines, field_mask, hsv, v_min=None):
        """Vectorized original criteria, with symmetric finite endpoint bounds.

        Both endpoints must lie in [0, width-frame_border] x
        [0, height-frame_border], also bounded by actual pixel indices. The
        original OR field membership and strict midpoint V/S tests are retained.
        """
        segments = normalize_segments(lines)
        if not len(segments):
            return np.empty((0, 4), np.float32)
        h, w = field_mask.shape[:2]
        x_limit = min(w - self.frame_border, w - 1)
        y_limit = min(h - self.frame_border, h - 1)
        finite = np.isfinite(segments).all(axis=1)
        bounded = ((segments[:, (0, 2)] >= 0).all(axis=1)
                   & (segments[:, (0, 2)] <= x_limit).all(axis=1)
                   & (segments[:, (1, 3)] >= 0).all(axis=1)
                   & (segments[:, (1, 3)] <= y_limit).all(axis=1))
        segments = segments[finite & bounded]
        if not len(segments):
            return np.empty((0, 4), np.float32)
        # Preserve the original scalar math.hypot precision after subtraction.
        delta = (segments[:, 2:] - segments[:, :2]).astype(np.float64)
        segments = segments[np.hypot(delta[:, 0], delta[:, 1]) >= self.min_seg_length]
        if not len(segments):
            return np.empty((0, 4), np.float32)
        starts = segments[:, :2].astype(np.intp)
        ends = segments[:, 2:].astype(np.intp)
        in_field = ((field_mask[starts[:, 1], starts[:, 0]] != 0)
                    | (field_mask[ends[:, 1], ends[:, 0]] != 0))
        mids = ((segments[:, :2] + segments[:, 2:]) / 2).astype(np.intp)
        if v_min is None:
            v_min = float(np.percentile(hsv[:, :, 2], 85))
        white = ((hsv[mids[:, 1], mids[:, 0], 2] > v_min)
                 & (hsv[mids[:, 1], mids[:, 0], 1] < self.white_s_max))
        return np.asarray(segments[in_field & white], dtype=np.float32)

    def _vertical_band_fallback(self, up_hsv, field_mask, v_min):
        h, w = up_hsv.shape[:2]
        white = ((up_hsv[:, :, 2] > v_min)
                 & (up_hsv[:, :, 1] < self.white_s_max) & (field_mask > 0))
        columns = white.sum(axis=0).astype(np.float32)
        # The projection is 1 x W: smoothing must run across its width.
        smooth = cv2.GaussianBlur(columns[None, :], (21, 1), 0)[0]
        peak = int(np.argmax(smooth))
        if smooth[peak] < 0.15 * h:
            return None
        half_peak = smooth[peak] / 2.0
        left = right = peak
        while left > 0 and smooth[left] > half_peak:
            left -= 1
        while right < w - 1 and smooth[right] > half_peak:
            right += 1
        half_width = (right - left) / 2.0 + 2.0
        mask = np.zeros((h, w), np.uint8)
        x0 = max(0, int(round(peak - half_width)))
        x1 = min(w, int(round(peak + half_width)) + 1)
        mask[:, x0:x1] = 255
        return mask

    def _sample_line_to_border(self, shape, p_min, p_max, direction):
        """Clip the infinite centreline to the rectangle and return two points.

        The inherited mask builder uses only the first and last samples, so
        allocating intermediate samples provides no useful information.
        """
        h, w = shape[:2]
        origin = np.asarray(p_min, dtype=np.float64)
        direction = np.asarray(direction, dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(origin).all() or not np.isfinite(norm) or norm < 1e-9:
            return None
        direction = direction / norm
        lower, upper = -np.inf, np.inf
        for coordinate, velocity, maximum in zip(origin, direction, (w - 1, h - 1)):
            if abs(velocity) < 1e-12:
                if coordinate < 0 or coordinate > maximum:
                    return None
                continue
            crossings = ((0.0 - coordinate) / velocity, (maximum - coordinate) / velocity)
            lower = max(lower, min(crossings))
            upper = min(upper, max(crossings))
        if lower > upper or not np.isfinite((lower, upper)).all():
            return None
        endpoints = origin + np.asarray((lower, upper))[:, None] * direction
        return np.clip(endpoints, (0, 0), (w - 1, h - 1)).astype(np.float32)

    def _build_band_mask(self, shape, sample_points, half_width):
        """Rasterize the band with bounded extent, including its full edge width."""
        h, w = shape[:2]
        mask = np.zeros((h, w), np.uint8)
        if sample_points is None or len(sample_points) < 2:
            return mask
        origin = np.asarray(sample_points[0], dtype=np.float64)
        delta = np.asarray(sample_points[-1], dtype=np.float64) - origin
        norm = float(np.linalg.norm(delta))
        if not np.isfinite(norm) or norm < 1e-6:
            return mask
        direction = delta / norm
        normal = np.array((-direction[1], direction[0]))
        corners = np.array(((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)))
        extent = (corners - origin) @ direction
        # Corner projections cover the whole rectangle even for a wide band
        # crossing an edge at a shallow angle; extent never grows with 1/dx.
        start = origin + (extent.min() - 1.0) * direction
        end = origin + (extent.max() + 1.0) * direction
        polygon = np.asarray((start + half_width * normal, end + half_width * normal,
                              end - half_width * normal, start - half_width * normal))
        cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)
        return mask


class FixedDetector(BaselineDetector):
    """Stage-one ROI detector; reuse one instance sequentially across frames.

    Hough fallback defaults to True, explicitly matching the legacy constructor.
    ``lsd_refine='STD'`` is an intentional algorithm change from baseline ADV.
    Other constructor parameters are forwarded to WhiteLineDetector unchanged.
    This class has no temporal tracking and produces uint8 0/255 geometric masks.
    """

    def __init__(self, *, lsd_refine="STD", use_hough_fallback=True, **detector_parameters):
        self._detector = _FixedCore(
            lsd_refine=lsd_refine, use_hough_fallback=use_hough_fallback,
            **detector_parameters,
        )

    def profile(self, image_bgr):
        from .profiling import profile_detector

        return profile_detector(self, image_bgr)
