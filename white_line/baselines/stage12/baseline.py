"""Auditable OpenCV compatibility adapter around the frozen ROI detector."""

from functools import wraps
from time import perf_counter_ns

import cv2
import numpy as np

from .legacy.lsd import WhiteLineDetector


ADAPTER_VERSION = "opencv-segment-shape-v1"
MASK_SEMANTICS = "geometric_band_visibility_unknown"


def normalize_segments(lines):
    """Accept OpenCV's (N, 1, 4) and (N, 4) representations, including None."""
    if lines is None:
        return np.empty((0, 4), dtype=np.float32)
    array = np.asarray(lines)
    if array.size == 0:
        return np.empty((0, 4), dtype=np.float32)
    if not ((array.ndim == 2 and array.shape[1] == 4) or
            (array.ndim == 3 and array.shape[1:] == (1, 4))):
        raise ValueError(f"Unexpected OpenCV line shape: {array.shape}")
    return array.reshape(-1, 4)


class _CompatibleDetector(WhiteLineDetector):
    # These methods reproduce the original operations, changing only array shape.
    def _lsd_detect_in_roi(self, roi_gray, field_mask, roi_hsv, v_min=None):
        lines, _, _, _ = self.line_segment_detector.detect(roi_gray)
        if lines is None:
            return np.zeros((0, 4), dtype=np.float32)
        return self._filter_segments(
            normalize_segments(lines), field_mask, roi_hsv, v_min)

    def _hough_detect_in_roi(self, roi_gray, field_mask, roi_hsv, v_min=None):
        edges = cv2.Canny(roi_gray, 40, 90, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi / 180, threshold=25,
            minLineLength=self.min_seg_length, maxLineGap=8)
        if lines is None:
            return np.zeros((0, 4), dtype=np.float32)
        return self._filter_segments(
            normalize_segments(lines).astype(np.float32), field_mask, roi_hsv, v_min)


STAGES = {
    "_upscale": "upscale",
    "_preprocess_gray": "gray_clahe",
    "_soccer_field_segmentation": "field_mask",
    "_lsd_detect_in_roi": "lsd_and_filter",
    "_candidate_directions": "candidate_directions",
    "_best_line": "fit_and_select",
    "_correct_by_white_band": "white_band_refinement",
    "_hough_detect_in_roi": "hough_and_filter",
    "_vertical_band_fallback": "vertical_fallback",
    "_sample_line_to_border": "extend_to_border",
    "_estimate_width": "estimate_width",
    "_build_band_mask": "draw_band",
    "_rescale_mask": "rescale_mask",
}


class BaselineDetector:
    """Frozen algorithm plus shape compatibility and explicit input validation.

    detect() returns an inferred geometric band, not visible-pixel segmentation.
    The original defaults and known algorithmic defects remain intact. Instances
    are for sequential reuse; profile() temporarily instruments instance methods.
    """

    def __init__(self, **detector_parameters):
        self._detector = _CompatibleDetector(**detector_parameters)

    def detect(self, image_bgr):
        if not isinstance(image_bgr, np.ndarray):
            raise ValueError("image_bgr must be a nonempty uint8 BGR numpy array")
        if (image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or
                image_bgr.shape[2] != 3 or min(image_bgr.shape[:2]) == 0):
            raise ValueError("image_bgr must have shape (H, W, 3), dtype uint8, H/W > 0")
        mask = self._detector.detect(image_bgr)
        if mask.shape != image_bgr.shape[:2] or mask.dtype != np.uint8:
            raise RuntimeError("Legacy detector returned an unexpected mask shape/dtype")
        return mask

    def profile(self, image_bgr):
        """Return (mask, stages) from a separate instrumented inference.

        ms is EXCLUSIVE of nested instrumented methods, accumulated over calls.
        E.g. fit_and_select excludes white_band_refinement. Uninstrumented work
        (HSV conversion, percentile, Python orchestration) is not in the stages.
        Timer overhead means these values must not replace detect() latency.
        """
        stages = {name: {"ms": 0.0, "calls": 0} for name in STAGES.values()}
        stack = []
        originals = {}

        def instrument(method, name):
            @wraps(method)
            def measured(*args, **kwargs):
                stack.append(0)
                started = perf_counter_ns()
                try:
                    return method(*args, **kwargs)
                finally:
                    elapsed = perf_counter_ns() - started
                    children = stack.pop()
                    stages[name]["ms"] += max(0, elapsed - children) / 1_000_000
                    stages[name]["calls"] += 1
                    if stack:
                        stack[-1] += elapsed
            return measured

        try:
            for method_name, stage in STAGES.items():
                originals[method_name] = self._detector.__dict__.get(method_name)
                setattr(self._detector, method_name,
                        instrument(getattr(self._detector, method_name), stage))
            mask = self.detect(image_bgr)
        finally:
            for method_name, original in originals.items():
                if original is None:
                    delattr(self._detector, method_name)
                else:
                    setattr(self._detector, method_name, original)
        return mask, stages
