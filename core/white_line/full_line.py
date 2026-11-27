"""Block-LSD parent-line tracking with frozen world widths and finite outputs.

No runtime image width feeds back into geometry. The image-prior diagnostic
entry explicitly cannot calibrate world widths or invent uncropped context.
"""
from __future__ import annotations

import math
import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Condition, RLock, get_ident
from time import perf_counter
import numpy as np

from ._optional import optional_module
from .block_lsd import observe_full_line
from .observation_preprocessing import prepare_observation_frame, prepare_local_observation_frame, validate_input_layout
from .geometry_filter import adaptive_track
from .field_geometry import DEFAULT_FIELD_SEGMENTS
from .observations import LineGeometry
from .projected_regions import (REGION_IDS, _clip_segment, _homography, _pixel_bbox,
    _project_regions_with_widths, _project_regions_with_widths_from_camera,
    world_to_image_from_camera)
from .protection_core import (ProtectedFrameResult, ProtectedRegionResult,
    ProtectionMotion, protection_alpha, regions_from_priors)
from .width_calibration import MatchWidthCalibrator, project_width_samples


def _checkout_profile_observer(name):
    """Resolve the profile/hybrid extension only when explicitly selected."""
    from importlib import import_module
    try:
        extension = import_module('.profile_observation', __package__)
    except ModuleNotFoundError as error:
        if error.name == __package__ + '.profile_observation':
            raise RuntimeError(
                'profile/hybrid observation requires the checkout-only profile_observation '
                'extension; the deployed core supports observer_mode="lsd"') from error
        raise
    return getattr(extension, name)


def observe_profile_line(*args, **kwargs):
    return _checkout_profile_observer('observe_profile_line')(*args, **kwargs)


def observe_lsd_profile_line(*args, **kwargs):
    return _checkout_profile_observer('observe_lsd_profile_line')(*args, **kwargs)


DEFAULT_PARENT_SEGMENTS = np.array([
    [[0., -34.], [0., 34.]], [[-36., -20.16], [-36., 20.16]],
    [[36., -20.16], [36., 20.16]]])


def _segments(value):
    result = np.asarray(value, np.float64)
    if result.shape not in ((3, 2, 2), (3, 2, 3)) or not np.isfinite(result).all():
        raise ValueError('Segments must have shape (3,2,2) or planar (3,2,3) and be finite')
    if result.shape == (3, 2, 3):
        if np.any(np.abs(result[..., 2]) > 1e-8):
            raise ValueError('Pitch lines must lie on z=0')
        result = result[..., :2]
    if np.any(np.linalg.norm(result[:, 1] - result[:, 0], axis=1) < 1e-6):
        raise ValueError('Physical segments must have positive length')
    return result.copy()


def _contained(parent, child, tolerance=1e-5):
    (x, y), (x1, y1) = parent.tolist()
    dx, dy = x1 - x, y1 - y
    length = math.hypot(dx, dy)
    if length == 0:
        return False
    dx, dy = dx / length, dy / length
    for cx, cy in child.tolist():
        u, v = cx - x, cy - y
        if abs(v * dx - u * dy) > tolerance or not -tolerance <= u * dx + v * dy <= length + tolerance:
            return False
    return True


def _validate_world_segments(parents, children):
    for region_id, parent, child in zip(REGION_IDS, parents, children):
        if not _contained(parent, child):
            raise ValueError(f'Each child must be a finite subsegment of its corresponding physical parent: {region_id}')


def _projection(frame_shape, H, segments, widths, padding, K=None, w2c=None):
    options = dict(segments=segments, physical_line_widths=[widths[key] for key in REGION_IDS],
                   padding=padding)
    return (_project_regions_with_widths(frame_shape, H, **options) if K is None else
            _project_regions_with_widths_from_camera(frame_shape, K, w2c, **options))


def _normal_offsets(line, points, normal):
    line_normal = line.normal
    denominator = float(line_normal @ normal)
    if abs(denominator) < .5:
        raise ValueError('Line direction is inconsistent with its physical prior')
    return -((points - line.p0) @ line_normal) / denominator


def _rigid_correction(prior, stable, reference):
    if type(stable) is LineGeometry and type(prior) is LineGeometry:
        prior_direction, stable_direction = prior.direction, stable.direction
        anchor = stable.p0
        if stable_direction @ prior_direction < 0:
            anchor = stable.p1
            stable_direction = (stable.p0 - stable.p1) / stable.length
    else:
        stable = stable.aligned_to(prior)
        prior_direction, stable_direction = prior.direction, stable.direction
        anchor = stable.p0
    stable_normal = np.array([-stable_direction[1], stable_direction[0]])
    reference = prior.p0 + float((reference - prior.p0) @ prior_direction) * prior_direction
    cosine = float(prior_direction @ stable_direction)
    sine = float(prior_direction[0] * stable_direction[1] - prior_direction[1] * stable_direction[0])
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    offset = float((anchor - reference) @ stable_normal) * stable_normal
    matrix = np.eye(3)
    matrix[:2, :2] = rotation
    matrix[:2, 2] = reference + offset - rotation @ reference
    return matrix


def _visible_width(geometry, shape):
    """Width of the visible target, without an offscreen parent's scale bias."""
    anchors = _clip_segment(np.stack((geometry.p0, geometry.p1)),
                            0, 0, shape[1] - 1, shape[0] - 1)
    if anchors is None:
        return min(geometry.width0, geometry.width1)
    fractions = np.clip((anchors - geometry.p0) @ geometry.direction / geometry.length, 0., 1.)
    widths = geometry.width0 + fractions * (geometry.width1 - geometry.width0)
    return float(np.min(widths))


def _scalar_diagnostics(values):
    """Own a small scalar summary, excluding image/point/detail collections."""
    return {key: value.item() if isinstance(value, np.generic) else value
        for key, value in values.items()
        if value is None or isinstance(value, (str, bool, int, float, np.generic))}


def _minimal_observation_diagnostics(values):
    result = _scalar_diagnostics(values)
    for key in ('timings_ms', 'uncertainty'):
        if key in values:
            result[key] = values[key]
    return result


def _minimal_process_diagnostics(values):
    if values is None:
        return None
    result = _scalar_diagnostics(values)
    if 'workers' in values:
        result['workers'] = [_scalar_diagnostics(worker) for worker in values['workers']]
    return result


class FullLineSegmenter:
    """Ordered tracking or independent single-frame observations, with fixed widths.

    Warmup is explicit; ``freeze_widths`` fails on missing evidence unless the
    caller explicitly provides fallback widths. Different matches require a
    new instance/profile. Same-match camera streams can share the saved profile.
    Constructor world segments provide match defaults for warmup and live
    world projection; the pixel endpoint entry uses only its frame inputs.
    Independent calls never consume or update temporal history and may arrive
    concurrently. Shared observer resources are serialized only while in use.
    """
    def __init__(self, *, match_id=None, coordinate_units='metres', width_profile=None,
                 parent_segments_world=None, segments_world=None,
                 child_only=False, estimate_motion=True, geometry_tau_ms=100.,
                 max_gap_ms=250., max_offset_px=16., min_calibration_quality=.5,
                 margin_px=0., feather_px=0., end_margin_px=0.,
                 bootstrap_width=.12, min_warmup_frames=3, observer_options=None,
                 observation_hold_ms=250., observer_mode='lsd', tracking_mode='ema',
                 adaptive_process_std_px=.02, warmup_lsd_options=None, observer_workers=1,
                 observer_execution='thread', processing_mode='ordered', independent_workers=0,
                 raster_backend='python', observer_granularity='parent', tile_group_size=4,
                 diagnostics_level='full', protection_policy='strict', inside_feather_px=0.,
                 independent_correction_px=4., independent_correction_width_ratio=2.,
                 independent_correction_mode='bounded', retry_rejected_targets=False, retry_blurred_targets=False):
        values = (geometry_tau_ms, max_gap_ms, max_offset_px, min_calibration_quality,
                  margin_px, feather_px, end_margin_px, bootstrap_width, observation_hold_ms)
        if not all(math.isfinite(v) and v >= 0 for v in values) or min(
                geometry_tau_ms, max_gap_ms, max_offset_px, bootstrap_width) <= 0:
            raise ValueError('Invalid full-line settings')
        if not 0 <= min_calibration_quality <= 1:
            raise ValueError('Calibration quality must be in [0,1]')
        if protection_policy not in ('strict', 'expanded'):
            raise ValueError('protection_policy must be strict or expanded')
        if protection_policy == 'strict' and any(value != 0 for value in (margin_px, feather_px, end_margin_px)):
            raise ValueError('Strict protection requires zero outside margin, feather and endpoint margin')
        if not math.isfinite(inside_feather_px) or inside_feather_px < 0:
            raise ValueError('inside_feather_px must be finite and nonnegative')
        if independent_correction_mode not in ('bounded', 'evidence'):
            raise ValueError('independent_correction_mode must be bounded or evidence')
        if independent_correction_px is not None and (
                isinstance(independent_correction_px, (bool, np.bool_)) or
                not math.isfinite(independent_correction_px) or independent_correction_px < 0):
            raise ValueError('independent_correction_px must be nonnegative or None')
        if (isinstance(independent_correction_width_ratio, (bool, np.bool_)) or
                not math.isfinite(independent_correction_width_ratio) or independent_correction_width_ratio <= 0):
            raise ValueError('independent_correction_width_ratio must be finite and positive')
        if observer_mode not in ('lsd', 'profile', 'hybrid') or tracking_mode not in ('ema', 'adaptive'):
            raise ValueError('Unknown observer/tracking mode')
        lsd_backends = (dict(observer_options or {}).get('lsd_backend'),
                        dict(warmup_lsd_options or {}).get('lsd_backend'))
        if retry_rejected_targets and (lsd_backends[0] != 'torch_parallel' or independent_correction_mode != 'evidence'):
            raise ValueError('Target retry requires torch_parallel with independent_correction_mode="evidence"')
        if retry_blurred_targets and not retry_rejected_targets:
            raise ValueError('Blurred target retry requires retry_rejected_targets=True')
        if (observer_options or {}).get('merge_target_reviews') and not retry_rejected_targets:
            raise ValueError('Merged target reviews require retry_rejected_targets=True')
        parallel_backends = ('cuda_parallel', 'torch_parallel')
        cuda_parallel = lsd_backends[0] in parallel_backends
        if lsd_backends[1] in parallel_backends or (cuda_parallel and lsd_backends[1] in ('cuda', 'cuda_optimized')):
            raise ValueError('Parallel line detection is live-only; width warmup requires CPU LSD')
        cuda_lsd_backends = tuple(dict.fromkeys(backend for backend in lsd_backends
            if backend in ('cuda', 'cuda_optimized')))
        cuda_lsd = bool(cuda_lsd_backends)
        if cuda_lsd and observer_mode != 'lsd':
            raise ValueError('CUDA LSD requires observer_mode="lsd"')
        if cuda_parallel and observer_mode != 'lsd':
            raise ValueError('CUDA parallel observer requires observer_mode="lsd"')
        if observer_mode != 'lsd':
            _checkout_profile_observer('observe_profile_line' if observer_mode == 'profile' else 'observe_lsd_profile_line')
        uncertainty_option = dict(observer_options or {}).get('compute_uncertainty')
        if (tracking_mode == 'adaptive' and isinstance(uncertainty_option, (bool, np.bool_))
                and not uncertainty_option):
            raise ValueError('Adaptive tracking requires observation uncertainty')
        if not math.isfinite(adaptive_process_std_px) or adaptive_process_std_px <= 0:
            raise ValueError('Adaptive process noise must be finite and positive')
        if (isinstance(observer_workers, bool) or not isinstance(observer_workers, (int, np.integer))
                or not 1 <= observer_workers <= 3):
            raise ValueError('observer_workers must be an integer in [1,3]')
        if observer_execution not in ('thread', 'process'):
            raise ValueError('observer_execution must be thread or process')
        if observer_execution == 'process' and observer_mode != 'lsd':
            raise ValueError('Process observers currently support LSD only')
        if processing_mode not in ('ordered', 'independent'):
            raise ValueError('processing_mode must be ordered or independent')
        if (isinstance(independent_workers, bool) or not isinstance(independent_workers, (int, np.integer))
                or not 0 <= independent_workers <= 4):
            raise ValueError('independent_workers must be an integer in [0,4]')
        if cuda_lsd and (observer_execution != 'thread' or observer_workers != 1 or independent_workers):
            raise ValueError('CUDA LSD requires one in-process observer and independent_workers=0')
        if cuda_parallel and (observer_execution != 'thread' or observer_workers != 1 or independent_workers):
            raise ValueError('CUDA parallel observer requires one in-process observer and independent_workers=0')
        if raster_backend not in ('python', 'auto', 'native'):
            raise ValueError('raster_backend must be python, auto or native')
        if observer_granularity not in ('parent', 'tile_group', 'auto'):
            raise ValueError('observer_granularity must be parent, tile_group or auto')
        if observer_granularity in ('tile_group', 'auto') and (
                observer_mode != 'lsd' or observer_execution != 'process'):
            raise ValueError('tile_group and auto observation require lsd mode and process execution')
        if (isinstance(tile_group_size, (bool, np.bool_)) or
                not isinstance(tile_group_size, (int, np.integer)) or tile_group_size < 1):
            raise ValueError('tile_group_size must be a positive integer')
        if diagnostics_level not in ('full', 'minimal'):
            raise ValueError('diagnostics_level must be full or minimal')
        self._parent_segments_world = _segments(
            DEFAULT_PARENT_SEGMENTS if parent_segments_world is None else parent_segments_world)
        self._segments_world = _segments(DEFAULT_FIELD_SEGMENTS if segments_world is None else segments_world)
        _validate_world_segments(self._parent_segments_world, self._segments_world)
        self._parent_segments_world.setflags(write=False)
        self._segments_world.setflags(write=False)
        self.observer_granularity = observer_granularity
        self.tile_group_size, self.diagnostics_level = int(tile_group_size), diagnostics_level
        self.processing_mode = processing_mode
        self.independent_workers, self.raster_backend = int(independent_workers), raster_backend
        self._independent_pool = None
        self._independent_pool_lock = RLock()
        self._independent_options = dict(match_id=match_id, coordinate_units=coordinate_units,
            parent_segments_world=self._parent_segments_world, segments_world=self._segments_world,
            child_only=child_only, estimate_motion=estimate_motion, geometry_tau_ms=geometry_tau_ms,
            max_gap_ms=max_gap_ms, max_offset_px=max_offset_px,
            min_calibration_quality=min_calibration_quality, margin_px=margin_px,
            feather_px=feather_px, end_margin_px=end_margin_px, bootstrap_width=bootstrap_width,
            min_warmup_frames=min_warmup_frames, observer_options=copy.deepcopy(observer_options),
            observation_hold_ms=observation_hold_ms, observer_mode=observer_mode, tracking_mode=tracking_mode,
            adaptive_process_std_px=adaptive_process_std_px, warmup_lsd_options=copy.deepcopy(warmup_lsd_options),
            observer_workers=observer_workers, observer_execution=observer_execution,
            processing_mode='independent', independent_workers=0, raster_backend=raster_backend,
            observer_granularity=observer_granularity, tile_group_size=int(tile_group_size),
            diagnostics_level=diagnostics_level, protection_policy=protection_policy,
            inside_feather_px=inside_feather_px, independent_correction_px=independent_correction_px,
            independent_correction_width_ratio=independent_correction_width_ratio,
            independent_correction_mode=independent_correction_mode, retry_rejected_targets=retry_rejected_targets,
            retry_blurred_targets=retry_blurred_targets)
        self.observer_workers = int(observer_workers)
        self._cuda_lsd_requested = cuda_lsd
        self._cuda_lsd_backends = cuda_lsd_backends
        self._cuda_parallel_requested = cuda_parallel
        self.observer_execution = observer_execution
        self._observer_executor = None
        self._process_pool = None
        self._closed = False
        self._closing = False
        self._lifecycle = Condition(RLock())
        self._active_calls = 0
        self._active_threads = {}
        self._ordered_active = False
        self._observer_resource_lock = RLock()
        self.observer_mode, self.tracking_mode = observer_mode, tracking_mode
        self.adaptive_process_std_px = adaptive_process_std_px
        self.width_calibrator = (MatchWidthCalibrator(match_id or 'default',
            coordinate_units=coordinate_units, min_frames=min_warmup_frames) if width_profile is None
            else MatchWidthCalibrator.from_profile(width_profile))
        if match_id is not None and match_id != self.width_calibrator.match_id:
            raise ValueError('A frozen profile belongs to a different match')
        self.match_id = self.width_calibrator.match_id
        self.child_only, self.geometry_tau_ms = bool(child_only), geometry_tau_ms
        self.observation_hold_ms = observation_hold_ms
        self.max_gap_ms, self.max_offset_px = max_gap_ms, max_offset_px
        self.min_calibration_quality = min_calibration_quality
        self.margin_px, self.feather_px, self.end_margin_px = margin_px, feather_px, end_margin_px
        self.protection_policy, self.inside_feather_px = protection_policy, float(inside_feather_px)
        self.independent_correction_px = independent_correction_px
        self.independent_correction_width_ratio = float(independent_correction_width_ratio)
        self.independent_correction_mode = independent_correction_mode
        self.retry_rejected_targets = retry_rejected_targets
        self.retry_blurred_targets = retry_blurred_targets
        self.bootstrap_width = bootstrap_width
        self.observer_options = dict(observer_options or {})
        self.observer_options.setdefault('search_radius_px', max_offset_px)
        # Width warmup always uses LSD, independently of the live observer.
        # Preserve historical LSD-mode configuration inheritance; profile and
        # hybrid live-only options must not leak into the warmup LSD signature.
        if warmup_lsd_options is None:
            self.warmup_lsd_options = (dict(self.observer_options)
                if observer_mode == 'lsd' and not cuda_parallel else {})
        else:
            self.warmup_lsd_options = dict(warmup_lsd_options)
        self.warmup_lsd_options.setdefault('search_radius_px', max_offset_px)
        # Reuse the same background-motion logic without constructing a
        # checkout-only visible-mask pipeline or archived compatibility model.
        self._motion_model = ProtectionMotion(estimate_motion=estimate_motion)
        self._warmup_seen = set()
        self._warmup_last = {}
        self.reset_tracking()

    @property
    def width_profile(self):
        return self.width_calibrator.profile

    def freeze_widths(self, fallback_widths=None):
        with self._lifecycle:
            if self._active_calls:
                raise RuntimeError('Cannot freeze widths during an active processing call')
            with self._independent_pool_lock:
                if self._independent_pool is not None:
                    self._independent_pool.close()
                    self._independent_pool = None
            return self.width_calibrator.freeze(fallback_widths)

    def _frame_pool(self):
        with self._independent_pool_lock:
            if self._independent_pool is None:
                pool_type = optional_module('independent_process').IndependentProcessPool
                options = copy.deepcopy(self._independent_options)
                if self.width_calibrator.frozen:
                    options['width_profile'] = self.width_profile
                self._independent_pool = pool_type(self.independent_workers, options)
            return self._independent_pool

    def _parent_observer_pool(self):
        # Both callers hold _observer_resource_lock throughout use of the pool.
        if self._process_pool is None:
            pool_type = optional_module('parallel_observation').ParentProcessPool
            self._process_pool = pool_type(self.observer_workers,
                backend=self.observer_options.get('backend', 'auto'), compact_results=True)
        return self._process_pool

    def _raster(self, shape, geometry, options):
        if self.raster_backend != 'python':
            from ._optional import native_evidence_module
            native = native_evidence_module()
            output = None if native is None else native.protection_alpha(shape, geometry, **options)
            if output is not None:
                return output
            if self.raster_backend == 'native':
                raise RuntimeError('Native protection raster backend is unavailable; install ./extras and build its native library')
        return protection_alpha(shape, geometry, **options)

    def _resolve_processing_mode(self, value):
        selected = self.processing_mode if value is None else value
        if selected not in ('ordered', 'independent'):
            raise ValueError('processing_mode must be ordered or independent')
        return selected

    @contextmanager
    def _active_call(self, processing_mode=None):
        """Protect lifetime, without ordering or waiting for another frame ID."""
        thread = get_ident()
        ordered = processing_mode == 'ordered'
        with self._lifecycle:
            if self._closed or self._closing:
                raise RuntimeError('FullLineSegmenter is closed or closing')
            if ordered and self._ordered_active:
                raise RuntimeError('Ordered processing calls must be serialized by the caller')
            self._active_calls += 1
            self._active_threads[thread] = self._active_threads.get(thread, 0) + 1
            if ordered:
                self._ordered_active = True
        try:
            yield
        finally:
            with self._lifecycle:
                self._active_calls -= 1
                remaining = self._active_threads[thread] - 1
                if remaining:
                    self._active_threads[thread] = remaining
                else:
                    del self._active_threads[thread]
                if ordered:
                    self._ordered_active = False
                self._lifecycle.notify_all()

    def close(self):
        """Release the optional persistent observer workers after the last frame.

        Closing rejects new calls and waits for active readers. The active
        caller itself cannot close its core while still processing a frame.
        """
        with self._lifecycle:
            if self._active_threads.get(get_ident(), 0):
                raise RuntimeError('Cannot close FullLineSegmenter from an active processing call')
            self._closing = True
            while self._active_calls:
                self._lifecycle.wait()
            self._closed = True
        with self._observer_resource_lock:
            if self._observer_executor is not None:
                self._observer_executor.shutdown(wait=True, cancel_futures=True)
                self._observer_executor = None
            if self._process_pool is not None:
                self._process_pool.close()
                self._process_pool = None
        with self._independent_pool_lock:
            if self._independent_pool is not None:
                self._independent_pool.close()
                self._independent_pool = None

    def start_observers(self, *, processing_mode=None, frame_shape=None, occlusion_dtype=None):
        """Optionally start process workers during match preparation, without frames.

        Otherwise their one-time startup is included in the first live call.
        Normal live calls always include shared input copies and IPC.
        """
        selected = self._resolve_processing_mode(processing_mode)
        if frame_shape is None and occlusion_dtype is not None:
            raise ValueError('occlusion_dtype requires frame_shape')
        if frame_shape is not None:
            validate_input_layout(frame_shape, occlusion_dtype)
        with self._active_call():
            cuda_startup_ms = 0.
            if self._cuda_parallel_requested:
                mark = perf_counter()
                if self.observer_options['lsd_backend'] == 'torch_parallel':
                    from ._torch_parallel import get_detector
                    detector = get_detector()
                    if self.observer_options.get('merge_target_reviews'):
                        detector.prepare(frame_shape, merge_reviews=True)
                    else:
                        detector.prepare(frame_shape)
                else:
                    optional_module('_cuda_parallel').get_detector()
                cuda_startup_ms = (perf_counter() - mark) * 1000.
            if self._cuda_lsd_requested:
                get_detector = optional_module('_cuda_lsd').get_detector
                mark = perf_counter()
                for backend in self._cuda_lsd_backends:
                    if backend == 'cuda_optimized':
                        get_detector(optimized=True)
                    else:
                        get_detector()
                cuda_startup_ms = (perf_counter() - mark) * 1000.
            if selected == 'independent' and self.independent_workers:
                pool = self._frame_pool()
                result = pool.start()
                if frame_shape is not None:
                    result = dict(result, input_preparation=pool.prepare(frame_shape,
                        occlusion_dtype=occlusion_dtype))
                return result
            with self._observer_resource_lock:
                if self.observer_execution == 'process' and self.observer_workers > 1:
                    pool = self._parent_observer_pool()
                    result = pool.start()
                    if frame_shape is not None:
                        result = dict(result, input_preparation=pool.prepare(frame_shape,
                            occlusion_dtype=occlusion_dtype))
                    return result
                result = dict(execution=self.observer_execution, workers=self.observer_workers,
                              startup_ms=cuda_startup_ms, frame_processing=False)
                if self._cuda_lsd_requested:
                    result.update(lsd_backend=self.observer_options.get('lsd_backend', 'opencv'),
                                  cuda_lsd_prepared=True)
                if self._cuda_parallel_requested:
                    result.update(lsd_backend=self.observer_options['lsd_backend'], cuda_parallel_prepared=True)
                return result

    def __enter__(self):
        if self._closed:
            raise RuntimeError('FullLineSegmenter is closed')
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def reset_tracking(self):
        with self._lifecycle:
            if self._active_calls:
                raise RuntimeError('Cannot reset tracking during an active processing call')
            self._history = {}
            self._covariances = {}
            self._covariance_normals = {}
            self._last_observed = {}
            self._frame_id = self._timestamp = self._scene = self._shape = self._mode = None
            self._previous_H = self._template = None
            self._motion_model.reset()

    def _validate(self, frame, frame_id, timestamp, scene_id, occlusion, quality, mode, force_cut,
                  processing_mode='ordered'):
        if self._closed:
            raise RuntimeError('FullLineSegmenter is closed')
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3
                or frame.shape[2] != 3 or min(frame.shape[:2]) < 2):
            raise ValueError('Expected uint8 HxWx3 BGR frame')
        if isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, (int, np.integer)):
            raise ValueError('frame_id must be an integer')
        if not math.isfinite(timestamp) or timestamp < 0 or not isinstance(scene_id, str) or not scene_id:
            raise ValueError('Invalid timestamp/scene')
        if not math.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError('calibration_confidence must be in [0,1]')
        if occlusion is not None and (not isinstance(occlusion, np.ndarray) or
                occlusion.shape != frame.shape[:2]):
            raise ValueError('Occlusion must be a finite full-frame mask')
        if processing_mode == 'independent':
            return 'independent_frame', 0.
        reset = ('first_frame' if self._frame_id is None else 'forced_cut' if force_cut else
                 'scene_changed' if scene_id != self._scene else
                 'shape_changed' if frame.shape != self._shape else
                 'input_mode_changed' if mode != self._mode else '')
        if not reset and (frame_id <= self._frame_id or timestamp <= self._timestamp):
            raise ValueError('Frame IDs and timestamps must increase within a shot')
        dt = 0. if reset else timestamp - self._timestamp
        if dt > self.max_gap_ms:
            reset = 'timestamp_gap'
        return reset, dt

    def _world_inputs(self, frame, world_to_image, K, w2c, parents, children, widths):
        if world_to_image is not None:
            if K is not None or w2c is not None:
                raise ValueError('Supply either world_to_image or K/w2c')
            H = _homography(world_to_image, 'world_to_image')
        else:
            H = world_to_image_from_camera(K, w2c)
        parent = self._parent_segments_world if parents is None else _segments(parents)
        child = self._segments_world if children is None else _segments(children)
        if parents is not None or children is not None:
            _validate_world_segments(parent, child)
        padding = math.ceil(self.max_offset_px + self.margin_px + self.feather_px + self.end_margin_px + 2)
        projected_parents = _projection(frame.shape, H, parent, widths, (padding, padding), K, w2c)
        projected_children = _projection(frame.shape, H, child, widths, (padding, padding), K, w2c)
        return H, parent, child, projected_parents, projected_children

    def observe_warmup(self, frame_bgr, frame_id, timestamp_ms, *, world_to_image=None,
                       K=None, w2c=None, parent_segments_world=None, segments_world=None,
                       scene_id='default', occlusion_mask=None, calibration_confidence=1.):
        started = perf_counter()
        if self.width_calibrator.frozen:
            raise RuntimeError('Cannot add warmup frames after widths have been frozen')
        self._validate(frame_bgr, frame_id, timestamp_ms, scene_id, occlusion_mask,
                       calibration_confidence, 'warmup', False)
        frame_key = (scene_id, int(frame_id))
        previous = self._warmup_last.get(scene_id)
        if frame_key in self._warmup_seen or (previous is not None and
                (frame_id <= previous[0] or timestamp_ms <= previous[1])):
            raise ValueError('Warmup frame IDs and timestamps must increase within a scene; no repeated frames')
        widths = dict.fromkeys(REGION_IDS, self.bootstrap_width)
        H, parent_world, _, parents, _ = self._world_inputs(frame_bgr, world_to_image, K, w2c,
            parent_segments_world, segments_world, widths)
        inverse = np.linalg.inv(H)
        prepared = prepare_observation_frame(frame_bgr, occlusion_mask=occlusion_mask)
        records = {}
        pending = []
        for index, region in enumerate(parents):
            if region.bbox is None or calibration_confidence < self.min_calibration_quality:
                records[region.region_id] = {'accepted': False, 'reason': 'unavailable_or_untrusted_projection',
                    'projection_status': region.status, 'projected_widths_px': None if region.widths is None else region.widths.tolist()}
                continue
            geometry = LineGeometry(*region.endpoints, *region.widths)
            obs = observe_full_line(frame_bgr, geometry, prepared=prepared, **self.warmup_lsd_options)
            direction = parent_world[index, 1] - parent_world[index, 0]
            direction /= np.linalg.norm(direction)
            world_normal = np.array([-direction[1], direction[0]])
            samples, weights, sample_diagnostics = project_width_samples(obs.width_samples,
                inverse, world_normal, fallback_normal=geometry.normal)
            pending.append((region.region_id, samples, weights))
            records[region.region_id] = {'observation': obs.diagnostics,
                'projected_widths_px': region.widths.tolist(), 'projection_status': region.status,
                'width_sample_diagnostics': sample_diagnostics}
        for key, samples, weights in pending:
            records[key].update(self.width_calibrator.add_frame(key, frame_key, samples, weights))
        self._warmup_seen.add(frame_key)
        self._warmup_last[scene_id] = (int(frame_id), float(timestamp_ms))
        return dict(phase='warmup', match_id=self.match_id, frame_id=int(frame_id),
            coordinate_units=self.width_calibrator.coordinate_units, lines=records,
            elapsed_ms=(perf_counter() - started) * 1000., preparation_ms=prepared.preparation_ms)

    def process(self, frame_bgr, frame_id, timestamp_ms, *, world_to_image=None, K=None, w2c=None,
                parent_segments_world=None, segments_world=None, scene_id='default',
                occlusion_mask=None, calibration_confidence=1., force_cut=False, motion_h=None,
                processing_mode=None):
        started = perf_counter()
        selected = self._resolve_processing_mode(processing_mode)
        with self._active_call(selected):
            if selected == 'independent' and self.independent_workers:
                return self._frame_pool().process_timed('process', frame_bgr, frame_id, timestamp_ms,
                    dict(world_to_image=world_to_image, K=K, w2c=w2c,
                        parent_segments_world=parent_segments_world, segments_world=segments_world,
                        scene_id=scene_id, occlusion_mask=occlusion_mask,
                        calibration_confidence=calibration_confidence, force_cut=force_cut, motion_h=motion_h), started)
            return self._process_world(frame_bgr, frame_id, timestamp_ms,
                world_to_image=world_to_image, K=K, w2c=w2c,
                parent_segments_world=parent_segments_world, segments_world=segments_world,
                scene_id=scene_id, occlusion_mask=occlusion_mask,
                calibration_confidence=calibration_confidence, force_cut=force_cut,
                motion_h=motion_h, processing_mode=selected, started=started)

    def _process_world(self, frame_bgr, frame_id, timestamp_ms, *, world_to_image, K, w2c,
                       parent_segments_world, segments_world, scene_id, occlusion_mask,
                       calibration_confidence, force_cut, motion_h, processing_mode, started):
        mark = perf_counter()
        if not self.width_calibrator.frozen:
            raise RuntimeError('Observe warmup and explicitly freeze widths before live processing')
        reset, dt = self._validate(frame_bgr, frame_id, timestamp_ms, scene_id, occlusion_mask,
                                   calibration_confidence, 'world', force_cut, processing_mode)
        profile = self.width_profile
        validation_ms = (perf_counter() - mark)*1000.
        mark = perf_counter()
        H, pw, cw, parents, children = self._world_inputs(frame_bgr, world_to_image, K, w2c,
            parent_segments_world, segments_world, profile['widths_world'])
        projection_ms = (perf_counter() - mark)*1000.
        template = np.r_[pw.ravel(), cw.ravel()]
        fallback = None
        if processing_mode == 'ordered':
            if self._template is not None and not np.array_equal(template, self._template):
                reset = 'template_changed'
            fallback = None if reset or self._previous_H is None else H @ np.linalg.inv(self._previous_H)
        return self._process(frame_bgr, frame_id, timestamp_ms, scene_id, parents, children,
            occlusion_mask, calibration_confidence, force_cut, motion_h, fallback, H,
            reset, dt, 'world', template, started, profile, processing_mode,
            validation_ms, projection_ms)

    def process_projected(self, frame_bgr, frame_id, timestamp_ms, *, priors, parent_priors=None,
                          scene_id='default', occlusion_mask=None, calibration_confidence=1.,
                          force_cut=False, motion_h=None, processing_mode=None):
        started = perf_counter()
        selected = self._resolve_processing_mode(processing_mode)
        with self._active_call(selected):
            if selected == 'independent' and self.independent_workers:
                return self._frame_pool().process_timed('process_projected', frame_bgr, frame_id, timestamp_ms,
                    dict(priors=priors, parent_priors=parent_priors, scene_id=scene_id,
                        occlusion_mask=occlusion_mask, calibration_confidence=calibration_confidence,
                        force_cut=force_cut, motion_h=motion_h), started)
            return self._process_image(frame_bgr, frame_id, timestamp_ms, priors=priors,
                parent_priors=parent_priors, scene_id=scene_id, occlusion_mask=occlusion_mask,
                calibration_confidence=calibration_confidence, force_cut=force_cut,
                motion_h=motion_h, processing_mode=selected, started=started)

    def _process_image(self, frame_bgr, frame_id, timestamp_ms, *, priors, parent_priors,
                       scene_id, occlusion_mask, calibration_confidence, force_cut,
                       motion_h, processing_mode, started):
        mark = perf_counter()
        reset, dt = self._validate(frame_bgr, frame_id, timestamp_ms, scene_id, occlusion_mask,
                                   calibration_confidence, 'image_diagnostic', force_cut, processing_mode)
        validation_ms = (perf_counter() - mark)*1000.
        mark = perf_counter()
        padding = math.ceil(self.max_offset_px + self.margin_px + self.feather_px + self.end_margin_px + 2)
        children = regions_from_priors(frame_bgr.shape, priors, padding=(padding, padding))
        parents = children
        if parent_priors is not None and parent_priors is not priors:
            parents = regions_from_priors(frame_bgr.shape, parent_priors, padding=(padding, padding))
            for parent, child in zip(parents, children):
                if child.endpoints is not None and (parent.endpoints is None or
                        not _contained(parent.endpoints, child.endpoints, tolerance=1e-3)):
                    raise ValueError('Image child must lie on its explicitly supplied parent')
        projection_ms = (perf_counter() - mark)*1000.
        result = self._process(frame_bgr, frame_id, timestamp_ms, scene_id, parents, children,
            occlusion_mask, calibration_confidence, force_cut, motion_h, None, None,
            reset, dt, 'image_diagnostic', None, started, None, processing_mode,
            validation_ms, projection_ms)
        result.diagnostics['context_limit'] = ('cropped_no_external_parent_support' if parent_priors is None
                                               else 'supplied_image_parent_no_world_width_calibration')
        return result

    def _track(self, prior, observed, old, motion, dt, shape, observation_age_ms=None,
               old_covariance=None, old_covariance_normal=None, motion_quality=1.):
        if self.tracking_mode == 'adaptive':
            return adaptive_track(prior, observed, old, motion, dt, shape,
                old_covariance=old_covariance, observation_age_ms=observation_age_ms,
                old_covariance_normal=old_covariance_normal,
                max_offset_px=self.max_offset_px, hold_ms=self.observation_hold_ms,
                fallback_tau_ms=self.geometry_tau_ms*2, motion_quality=motion_quality,
                process_std_px=self.adaptive_process_std_px)
        anchors = _clip_segment(np.stack((prior.p0, prior.p1)), 0, 0, shape[1] - 1, shape[0] - 1)
        if anchors is None or np.linalg.norm(anchors[1] - anchors[0]) < 2:
            return prior, dict(observation_used=False, history_used=False, reason='insufficient_visible_parent')
        prior_normal = prior.normal
        current = np.zeros(2)
        reliable = observed is not None and observed.geometry is not None and observed.confidence >= .25
        if reliable:
            current = _normal_offsets(observed.geometry, anchors, prior_normal)
            if np.max(np.abs(current)) > self.max_offset_px * 1.5:
                reliable = False
                current[:] = 0
        detail = dict(observation_used=bool(reliable), history_used=False,
                      observation_age_ms=0. if reliable else observation_age_ms,
                      holding_missing_observation=False)
        if old is not None and motion is not None:
            try:
                predicted = old.transformed(motion).aligned_to(prior)
                offsets = _normal_offsets(predicted, anchors, prior_normal)
                if np.max(np.abs(offsets)) <= max(20., 4 * prior.width):
                    holding = (not reliable and observation_age_ms is not None
                        and self.observation_hold_ms > 0
                        and observation_age_ms <= self.observation_hold_ms)
                    gain = (0. if holding else 1 - math.exp(-dt /
                        (self.geometry_tau_ms * (1. if reliable else 2.))))
                    current = offsets + gain * (current - offsets)
                    detail.update(history_used=True, update_weight=gain,
                                  holding_missing_observation=holding)
                else:
                    detail['history_rejected'] = 'large_projection_motion_disagreement'
            except ValueError:
                detail['history_rejected'] = 'invalid_motion_geometry'
        current = np.clip(current, -self.max_offset_px, self.max_offset_px)
        stable = LineGeometry(*(anchors + current[:, None] * prior_normal), prior.width0, prior.width1)
        detail['anchor_normal_offsets_px'] = current.tolist()
        return stable, detail

    def _independent_correction(self, prior, observed, target, shape, *, materialize_parent=True):
        """Align the projected line to an accepted current-frame fit."""
        evidence = self.independent_correction_mode == 'evidence'
        cap = None if evidence else min(self.max_offset_px, self.independent_correction_px,
                                        self.independent_correction_width_ratio * _visible_width(target, shape))
        detail = dict(observation_used=False, history_used=False,
                      independent_correction_mode=self.independent_correction_mode,
                      independent_correction_limit_px=cap, raw_correction_bound_px=0.,
                      correction_linear_range_px=None if evidence else float(.75 * cap),
                      applied_correction_bound_px=0., confidence_weight=0., correction_scale=0.,
                      reason='independent_no_reliable_observation')
        if cap == 0:
            detail['reason'] = 'independent_projection_only'
            return prior, np.eye(3), detail
        if observed.geometry is None or not math.isfinite(observed.confidence):
            return prior, np.eye(3), detail
        if evidence and observed.confidence < .15:
            return prior, np.eye(3), detail
        center = target.midpoint
        translation = observed.diagnostics.get('visible_translation_px')
        if evidence and translation is not None:
            raw = np.eye(3)
            raw[:2, 2] = translation * target.normal
        else:
            raw = _rigid_correction(prior, observed.geometry, center)
        shift = raw[:2, :2] @ center + raw[:2, 2] - center
        angle = math.atan2(raw[1, 0], raw[0, 0])
        radius = .5 * math.hypot(target.length, max(target.width0, target.width1))
        bound = float(np.linalg.norm(shift) + radius * abs(angle))
        if evidence:
            weight = scale = 1.
            correction = raw
            applied_bound = bound
        else:
            # Smoothly increase trust above the observer's acceptance floor.
            fraction = float(np.clip((observed.confidence - .15) / .45, 0., 1.))
            weight = fraction * fraction * (3. - 2. * fraction)
            # Preserve small corrections and smoothly saturate the final quarter of the budget.
            knee = .75 * cap
            amplitude = bound if bound <= knee else knee + (cap - knee) * math.tanh((bound - knee) / (cap - knee))
            scale = weight if bound <= 1e-12 else weight * amplitude / bound
            shift, angle = shift * scale, angle * scale
            cosine, sine = math.cos(angle), math.sin(angle)
            rotation = np.array([[cosine, -sine], [sine, cosine]])
            correction = np.eye(3)
            correction[:2, :2] = rotation
            correction[:2, 2] = center + shift - rotation @ center
            applied_bound = float(np.linalg.norm(shift) + radius * abs(angle))
        stable = None
        if materialize_parent:
            endpoints = np.array((prior.p0, prior.p1)) @ correction[:2, :2].T + correction[:2, 2]
            stable = LineGeometry(*endpoints, prior.width0, prior.width1)
        detail.update(observation_used=bool(weight > 0), confidence_weight=float(weight),
                      raw_correction_bound_px=bound, correction_scale=float(scale),
                      applied_correction_bound_px=applied_bound,
                      reason='independent_evidence_correction' if evidence else 'independent_projection_anchored_correction')
        return stable, correction, detail

    def _observe_parents(self, frame, priors, prepared, occlusion, observer, *, retry_children=None):
        """Collect one frame's observations; only reusable pools need a lock."""
        mark = perf_counter()
        observations = [None] * len(priors)
        jobs = [(index, prior) for index, prior in enumerate(priors) if prior is not None]
        process_info = None
        resource_wait_ms = 0.
        options = dict(self.observer_options)
        if self.observer_mode == 'lsd':
            # Live geometry always uses frozen projected widths. Width evidence
            # remains enabled by default on the public/warmup observer path.
            options.setdefault('collect_width_samples', False)
            options['diagnostics_level'] = self.diagnostics_level
        if options.get('lsd_backend') in ('cuda_parallel', 'torch_parallel'):
            from .parallel_line import observe_parallel_parents
            targets = None if retry_children is None else [child.endpoints for child in retry_children]
            merged = retry_children is not None and options.pop('merge_target_reviews', False)
            observations = observe_parallel_parents(frame, priors, prepared=prepared, _support_targets=targets,
                _retry_children=retry_children if merged else None, _retry_blurred=self.retry_blurred_targets, **options)
            if len(observations) != len(priors) or any(prior is None and observed is not None
                    for prior, observed in zip(priors, observations)):
                raise ValueError('Parallel observer must preserve parent slots')
            if retry_children is not None and not merged:
                from .parallel_line import retry_rejected_segments
                retry_rejected_segments(frame, priors, observations, retry_children, prepared=prepared,
                                        options=options, retry_blurred=self.retry_blurred_targets)
            return observations, (perf_counter()-mark)*1000., process_info, resource_wait_ms
        if options.get('lsd_backend') == 'cuda_optimized' and len(jobs) > 1:
            from .block_lsd import observe_full_lines_cuda
            observations = observe_full_lines_cuda(frame, priors, prepared=prepared, **options)
            return observations, (perf_counter()-mark)*1000., process_info, resource_wait_ms
        grouped = (self.observer_granularity == 'tile_group' or
            (self.observer_granularity == 'auto' and len(jobs) == 1))
        if self.observer_workers > 1 and (len(jobs) > 1 or (grouped and jobs)):
            waiting = perf_counter()
            with self._observer_resource_lock:
                resource_wait_ms = (perf_counter() - waiting)*1000.
                if self.observer_execution == 'process':
                    pool = self._parent_observer_pool()
                    observations = pool.observe_current(frame, priors, occlusion, options,
                        group_size=self.tile_group_size if grouped else None)
                    # The next concurrent call may replace the pool diagnostics.
                    # Own this small metadata before releasing the resource lock.
                    process_info = (copy.deepcopy(pool.diagnostics)
                        if self.diagnostics_level == 'full' else
                        _minimal_process_diagnostics(pool.diagnostics))
                    process_info['effective_granularity'] = 'tile_group' if grouped else 'parent'
                else:
                    if self._observer_executor is None:
                        self._observer_executor = ThreadPoolExecutor(max_workers=self.observer_workers,
                            thread_name_prefix='white-line-observer')
                    futures = []
                    try:
                        for index, prior in jobs:
                            futures.append((index, self._observer_executor.submit(
                                observer, frame, prior, prepared=prepared, **options)))
                        for index, future in futures:
                            observations[index] = future.result()
                    except BaseException:
                        # Drain all readers before returning the frame to the
                        # caller. No temporal state has been committed yet.
                        for _, future in futures:
                            future.cancel()
                        for _, future in futures:
                            try:
                                future.result()
                            except BaseException:
                                pass
                        raise
        else:
            for index, prior in jobs:
                observations[index] = observer(frame, prior, prepared=prepared, **options)
        return observations, (perf_counter()-mark)*1000., process_info, resource_wait_ms

    def _process(self, frame, frame_id, timestamp, scene, parents, children, occlusion, quality,
                 force_cut, motion_h, fallback, H, reset, dt, mode, template, started, profile,
                 processing_mode='ordered', validation_ms=0., projection_ms=0.):
        independent = processing_mode == 'independent'
        supplied = None if motion_h is None else _homography(motion_h, 'motion_h')
        # Finite-mask validation and normalized storage are shared across all
        # parent observers and completed before any motion estimation.
        prepare = prepare_local_observation_frame if self.observer_mode == 'lsd' else prepare_observation_frame
        prepared = prepare(frame, occlusion_mask=occlusion)
        if independent:
            motion = small = allowed = None
            motion_info = dict(source='independent_frame', quality=0., estimate={}, elapsed_ms=0.,
                calibration_jitter_independently_observed=False,
                supplied_motion_ignored=supplied is not None)
        else:
            motion, small, allowed, motion_info = self._motion_model._motion(
                frame, occlusion, reset, supplied, fallback)
        history, covariances, covariance_normals, last_observed, regions, parent_diagnostics = {}, {}, {}, {}, [], {}
        tracking_ms, raster_ms = 0., 0.
        observer = {'lsd': observe_full_line, 'profile': observe_profile_line,
                    'hybrid': observe_lsd_profile_line}[self.observer_mode]
        priors = []
        for parent, child in zip(parents, children):
            observation_region = child if self.child_only else parent
            # A visible parent can maintain ordered tracking until its target
            # re-enters. In independent mode that observation has no consumer.
            track_parent = child.bbox is not None or not independent
            priors.append(LineGeometry(*observation_region.endpoints, *observation_region.widths)
                if track_parent and observation_region.bbox is not None
                and quality >= self.min_calibration_quality else None)
        retry = independent and self.retry_rejected_targets and not self.child_only
        observations, observation_ms, process_info, resource_wait_ms = self._observe_parents(
            frame, priors, prepared, occlusion, observer, retry_children=children if retry else None)
        full_evidence = independent and self.independent_correction_mode == 'evidence'
        raster_options = dict(margin_px=self.margin_px, feather_px=self.feather_px,
                              end_margin_px=self.end_margin_px, policy=self.protection_policy,
                              inside_feather_px=self.inside_feather_px)
        for parent, child, prior, observation in zip(parents, children, priors, observations):
            stable = correction = None
            target = None
            detail = dict(observation_used=False, history_used=False)
            scope = 'child_only' if self.child_only else 'full_parent'
            if observation is not None:
                mark = perf_counter()
                last_seen = None if independent or reset else self._last_observed.get(parent.region_id)
                if full_evidence or (independent and self.independent_correction_px is not None):
                    target = prior if child.endpoints is None else LineGeometry(*child.endpoints, *child.widths)
                    if retry and observation.diagnostics.get('observation_scope') == 'target_retry':
                        scope, prior = 'target_retry', target
                    stable, correction, detail = self._independent_correction(prior, observation, target,
                        frame.shape, materialize_parent=child.bbox is None)
                else:
                    stable, detail = self._track(prior, observation,
                        None if independent or reset else self._history.get(parent.region_id), motion, dt, frame.shape,
                        None if last_seen is None else timestamp - last_seen,
                        old_covariance=None if independent or reset else self._covariances.get(parent.region_id),
                        old_covariance_normal=None if independent or reset else self._covariance_normals.get(parent.region_id),
                        motion_quality=motion_info.get('quality', 1.))
                    reference = stable.midpoint
                    correction = _rigid_correction(prior, stable, reference)
                if not independent:
                    if detail['observation_used']:
                        last_observed[parent.region_id] = float(timestamp)
                    elif last_seen is not None and detail['history_used']:
                        last_observed[parent.region_id] = last_seen
                if not independent:
                    history[parent.region_id] = LineGeometry(stable.p0, stable.p1, stable.width0, stable.width1)
                    if 'anchor_covariance_px2' in detail:
                        covariances[parent.region_id] = np.asarray(detail['anchor_covariance_px2'], float).copy()
                        covariance_normals[parent.region_id] = np.asarray(detail['covariance_normal'], float).copy()
                tracking_ms += (perf_counter() - mark) * 1000.
            summary_detail = detail if self.diagnostics_level == 'full' or full_evidence else _scalar_diagnostics(detail)
            observation_detail = (None if observation is None else observation.diagnostics
                if self.diagnostics_level == 'full' else
                _minimal_observation_diagnostics(observation.diagnostics))
            parent_diagnostics[parent.region_id] = {**summary_detail,
                'observation': observation_detail,
                'confidence': 0. if observation is None else float(observation.confidence),
                'support': 0. if observation is None else float(observation.support),
                'observation_scope': scope}
            if self.diagnostics_level == 'full':
                parent_diagnostics[parent.region_id]['observed_geometry'] = (
                    None if observation is None or observation.geometry is None else observation.geometry.to_dict())
            base = dict(region_id=child.region_id, bbox=child.bbox, status=child.status,
                projected_endpoints=None if child.endpoints is None else child.endpoints.copy(),
                geometry=None, geometry_band=None, visible_mask=None, visible_confidence=None,
                search_band=None, target_extent=None, timings_ms={}, diagnostics={})
            if child.bbox is None:
                base['diagnostics']['protection'] = dict(status=child.status, parent_updated=stable is not None)
                if independent:
                    base['diagnostics']['protection']['history_used'] = False
                regions.append(ProtectedRegionResult(**base)); continue
            raw_geometry = target if target is not None else LineGeometry(*child.endpoints, *child.widths)
            endpoints = child.endpoints
            corrected = endpoints
            if correction is not None:
                homogeneous = np.empty((2, 3))
                homogeneous[:, :2] = endpoints
                homogeneous[:, 2] = 1.
                corrected = (homogeneous @ correction.T)[:, :2]
            # A rigid correction is shared by both physical boundaries. Scale
            # its strength if child extrapolation would leave the search domain.
            if not full_evidence and np.max(np.linalg.norm(corrected - endpoints, axis=1)) > self.max_offset_px:
                center = endpoints.mean(0)
                shift = corrected.mean(0) - center
                angle = math.atan2(correction[1, 0], correction[0, 0])
                bound = np.linalg.norm(shift) + .5 * raw_geometry.length * abs(angle)
                strength = min(1., self.max_offset_px / max(bound, 1e-8))
                cosine, sine = math.cos(angle * strength), math.sin(angle * strength)
                rotation = np.array([[cosine, -sine], [sine, cosine]])
                corrected = (endpoints - center) @ rotation.T + center + strength * shift
                detail['child_correction_limited'] = True
            geometry = LineGeometry(*corrected, *child.widths)
            # Include rotated boundary/feather support even for close-up lines
            # whose physical projection is wider than the position search.
            radius = .5 * max(child.widths) + self.margin_px + self.feather_px
            extension = self.end_margin_px + self.feather_px
            dx, dy = map(abs, geometry.direction)
            left, top, right, bottom = _pixel_bbox(corrected, frame.shape[1], frame.shape[0],
                radius * dy, radius * dx, extension * dx, extension * dy)
            x0, y0 = min(child.bbox[0], left), min(child.bbox[1], top)
            x1, y1 = max(child.bbox[2], right), max(child.bbox[3], bottom)
            base['bbox'] = (x0, y0, x1, y1)
            raw_local = raw_geometry.translated(-x0, -y0)
            fitted_local = geometry.translated(-x0, -y0)
            mark = perf_counter()
            raw_alpha = self._raster((y1-y0, x1-x0), raw_local, raster_options)
            alpha = self._raster((y1-y0, x1-x0), fitted_local, raster_options)
            if quality < self.min_calibration_quality:
                alpha.fill(0); raw_alpha.fill(0)
            raster_ms += (perf_counter() - mark) * 1000.
            status = 'protected' if quality >= self.min_calibration_quality else 'calibration_untrusted'
            base.update(status=status, geometry=geometry,
                diagnostics={'protection': {**summary_detail,
                    **({'child_correction_limited': True} if detail.get('child_correction_limited') else {}),
                    'status': status, 'parent_id': parent.region_id,
                    'projected_widths_px': child.widths.tolist(),
                    'output_widths_px': [geometry.width0, geometry.width1],
                    'width_source': 'diagnostic_pixel_prior' if profile is None else 'frozen_world_width_projection',
                    'world_width_source': None if profile is None else profile['records'][child.region_id]['source'],
                    'protection_policy': self.protection_policy,
                    'outside_margin_px': self.margin_px, 'outside_feather_px': self.feather_px,
                    'inside_feather_px': self.inside_feather_px,
                    'visible_mask_status': 'not_computed_separate_baseline_available',
                    'pixel_threshold_holes': False, 'parent_extent_protected': False}})
            regions.append(ProtectedRegionResult(**base, protection_alpha=alpha, raw_protection_alpha=raw_alpha,
                protection_geometry=geometry, raw_protection_geometry=raw_geometry))
        # Independent processing neither reads nor commits temporal state. Its
        # resources may be reused, but its geometry depends on this frame only.
        if not independent:
            # Commit only after the complete frame succeeds; no output aliases state.
            self._history = history
            self._covariances = covariances
            self._covariance_normals = covariance_normals
            self._last_observed = last_observed
            self._frame_id, self._timestamp, self._scene = int(frame_id), float(timestamp), scene
            self._shape, self._mode = frame.shape, mode
            self._previous_H = None if H is None else H.copy()
            self._template = None if template is None else template.copy()
            self._motion_model._previous_small, self._motion_model._previous_allowed = small, allowed
        frame_diagnostics = dict(reset_reason=reset, parents=parent_diagnostics, protection_motion=motion_info,
            match_id=self.match_id, processing_mode=processing_mode,
            history_used=any(parent['history_used'] for parent in parent_diagnostics.values()),
            width_feedback_from_live_pixels=False, child_only=self.child_only,
            observer_mode=self.observer_mode, tracking_mode=self.tracking_mode,
            observer_workers=self.observer_workers, observer_execution=self.observer_execution,
            independent_workers=self.independent_workers, raster_backend=self.raster_backend,
            observer_granularity=self.observer_granularity, tile_group_size=self.tile_group_size,
            diagnostics_level=self.diagnostics_level, process_observers=process_info,
            protection_policy=self.protection_policy, inside_feather_px=self.inside_feather_px,
            independent_correction_px=self.independent_correction_px,
            independent_correction_width_ratio=self.independent_correction_width_ratio,
            independent_correction_mode=self.independent_correction_mode,
            observation_stage_is_wall_time=True, alpha_semantics='one_preserves_current_original_pixels')
        if self.diagnostics_level == 'full':
            frame_diagnostics['width_profile'] = profile
        else:
            frame_diagnostics['protection_motion'] = _scalar_diagnostics(motion_info)
            frame_diagnostics['protection_motion']['estimate'] = _scalar_diagnostics(motion_info.get('estimate', {}))
            frame_diagnostics['width_profile_summary'] = (None if profile is None else
                dict(match_id=profile['match_id'], coordinate_units=profile['coordinate_units'],
                     frozen=True, widths_world=dict(profile['widths_world'])))
        return ProtectedFrameResult(int(frame_id), float(timestamp), scene, tuple(frame.shape), regions,
            dict(total=(perf_counter()-started)*1000., block_observation=observation_ms,
                 input_validation=validation_ms, projection=projection_ms,
                 position_tracking=tracking_ms, protection_raster=raster_ms,
                 protection_motion=motion_info['elapsed_ms'], shared_preparation=prepared.preparation_ms,
                 observer_resource_wait=resource_wait_ms),
            frame_diagnostics)
