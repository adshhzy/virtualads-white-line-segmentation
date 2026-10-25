"""Separate, instance-local stage profiling for baseline and stage-one detectors.

No cv2 globals are patched. Timings are EXCLUSIVE of nested measured calls:
lsd_dispatch excludes native_lsd and segment_filter; hough_and_dispatch excludes
segment_filter; fit_and_select excludes white_band_refinement. Wrapper overhead
and uninstrumented orchestration are not fully represented. This diagnostic pass
must run separately from ordinary detect() latency measurements.
"""

from functools import wraps
from time import perf_counter_ns

from .baseline import STAGES


PROFILE_STAGES = {
    **STAGES,
    "_lsd_detect_in_roi": "lsd_dispatch",
    "_hough_detect_in_roi": "hough_and_dispatch",
    "_filter_segments": "segment_filter",
}
_ABSENT = object()


class _LSDProxy:
    def __init__(self, wrapped, measured_detect):
        self._wrapped = wrapped
        self.detect = measured_detect

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


def profile_detector(detector, image_bgr):
    """Return (unchanged mask, {stage: {ms, calls}}) for one diagnostic run.

    Accepts BaselineDetector, FixedDetector, or a compatible internal detector.
    The detector must not be used concurrently: wrappers are attached only to
    this instance, then restored even when detection raises. Nested profiling
    of the same instance is rejected. Original baseline.profile() is untouched.
    """
    core = getattr(detector, "_detector", detector)
    if getattr(core, "_white_line_profile_active", False):
        raise RuntimeError("This detector is already being profiled")
    stages = {name: {"ms": 0.0, "calls": 0} for name in PROFILE_STAGES.values()}
    stages["native_lsd"] = {"ms": 0.0, "calls": 0}
    stack = []
    originals = {}
    native_lsd = core.line_segment_detector

    def instrument(method, stage):
        @wraps(method)
        def measured(*args, **kwargs):
            stack.append(0)
            started = perf_counter_ns()
            try:
                return method(*args, **kwargs)
            finally:
                elapsed = perf_counter_ns() - started
                children = stack.pop()
                stages[stage]["ms"] += max(0, elapsed - children) / 1_000_000
                stages[stage]["calls"] += 1
                if stack:
                    stack[-1] += elapsed
        return measured

    core._white_line_profile_active = True
    try:
        for method_name, stage in PROFILE_STAGES.items():
            method = getattr(core, method_name)
            originals[method_name] = core.__dict__.get(method_name, _ABSENT)
            setattr(core, method_name, instrument(method, stage))
        core.line_segment_detector = _LSDProxy(
            native_lsd, instrument(native_lsd.detect, "native_lsd"))
        mask = detector.detect(image_bgr)
    finally:
        core.line_segment_detector = native_lsd
        for method_name, original in reversed(tuple(originals.items())):
            if original is _ABSENT:
                delattr(core, method_name)
            else:
                setattr(core, method_name, original)
        delattr(core, "_white_line_profile_active")
    return mask, stages
