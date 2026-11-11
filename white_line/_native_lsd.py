"""Optional audited C kernels; loading never compiles or changes the environment.

Run ``scripts/development/build_native_lsd.py`` explicitly to build the local binary. The
portable Python observer remains available when no matching build exists.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import threading

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parent
_SOURCE = _ROOT / "_native_lsd.c"
_DIRECTORY = _ROOT / "_native_bin"
_MANIFEST = _DIRECTORY / "manifest.json"
_LIBRARY = None
_STATUS = None
_LOAD_LOCK = threading.Lock()
_FLOAT_POINTER = ctypes.POINTER(ctypes.c_float)
_REMAPPER = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    _FLOAT_POINTER, _FLOAT_POINTER, _FLOAT_POINTER)
_ADDRESS = ctypes.c_void_p
_FLOAT64_NORMALIZATION = int((np.ones(1, np.float32) - np.float64(1.)).dtype == np.float64)
_FLOAT32_QUALITY = int(np.asarray(np.float32(1.) / (np.float32(1.) + 10.)).dtype == np.float32)
_REMAP_STATE = threading.local()


class _RemapContext:
    """Only one synchronous C invocation owns these borrowed planes/views."""
    __slots__ = ('planes', 'errors', 'flat_buffers', 'shaped_buffers',
                 'workspace_elements', 'workspace_buffer_type')

    def __init__(self, gray, valid, workspace_elements):
        self.planes = (gray, valid)
        self.errors = []
        self.flat_buffers = None
        self.shaped_buffers = {}
        self.workspace_elements = workspace_elements
        self.workspace_buffer_type = ctypes.c_float * workspace_elements

    def clear(self):
        self.shaped_buffers.clear()
        self.flat_buffers = self.planes = None
        self.errors.clear()


def _dispatch_remap(plane, rows, columns, map_x, map_y, destination):
    stack = getattr(_REMAP_STATE, 'stack', None)
    if not stack:
        return -1
    context = stack[-1]
    cached = mx = my = dst = None
    try:
        shape = (rows, columns)
        cached = context.shaped_buffers.get(shape)
        if cached is None:
            if context.flat_buffers is None:
                # from_address keeps no ctypes pointer ownership cycles. The
                # views are owned by this invocation, not by the global callback.
                context.flat_buffers = tuple(np.ndarray((context.workspace_elements,), np.float32,
                    buffer=context.workspace_buffer_type.from_address(ctypes.addressof(pointer.contents)))
                    for pointer in (map_x, map_y, destination))
            cached = tuple(buffer[:rows*columns].reshape(shape) for buffer in context.flat_buffers)
            context.shaped_buffers[shape] = cached
        mx, my, dst = cached
        cv2.remap(context.planes[plane], mx, my, cv2.INTER_LINEAR, dst=dst,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return 0
    except BaseException as error:
        context.errors.append(error)
        # An exception traceback may outlive C Scratch. Keep no callback-local
        # ndarray views in that traceback; context.clear releases cached views.
        cached = mx = my = dst = None
        return -1


# libffi prepares one callback for the module lifetime. Its Python function has
# no closure over images; each caller thread exposes only its active stack top.
_REMAP_CALLBACK = _REMAPPER(_dispatch_remap)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_backend_status():
    """Load once after checking source, binary, platform and ABI fingerprints."""
    global _LIBRARY, _STATUS
    if _STATUS is not None:
        return dict(_STATUS)
    status = dict(available=False, raster_available=False, strict_raster_available=False,
        reason="not_built", abi=1,
        source_path=str(_SOURCE), source_sha256=_sha256(_SOURCE),
        manifest_path=str(_MANIFEST), manifest_sha256=None, binary_path=None,
        binary_sha256=None, platform=sys.platform, machine=platform.machine(),
        float64_normalization=bool(_FLOAT64_NORMALIZATION),
        float32_quality=bool(_FLOAT32_QUALITY))
    try:
        manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
        status["manifest_sha256"] = _sha256(_MANIFEST)
        name = manifest["binary"]
        if not isinstance(name, str) or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("invalid binary path")
        binary = _DIRECTORY / name
        if not binary.resolve().is_relative_to(_DIRECTORY.resolve()):
            raise ValueError("binary escapes native directory")
        status.update(binary_path=str(binary), binary_sha256=_sha256(binary))
        if manifest.get("schema") != "white-line-native-lsd-v1" or manifest.get("abi") != 1:
            raise ValueError("unsupported build manifest")
        if manifest.get("platform") != sys.platform or manifest.get("machine") != platform.machine():
            raise ValueError("build platform differs")
        if manifest.get("source_sha256") != status["source_sha256"]:
            raise ValueError("native source differs from build")
        if manifest.get("binary_sha256") != status["binary_sha256"]:
            raise ValueError("native binary SHA differs")
        library = ctypes.CDLL(str(binary))
        library.wl_abi_version.argtypes = []
        library.wl_abi_version.restype = ctypes.c_int
        if library.wl_abi_version() != 1:
            raise ValueError("native ABI differs")
        library.wl_workspace_elements.argtypes = []
        library.wl_workspace_elements.restype = ctypes.c_int
        status["workspace_elements"] = library.wl_workspace_elements()
        if not 1 <= status["workspace_elements"] <= 65536:
            raise ValueError("invalid native workspace capacity")
        # The wrappers below validate and retain contiguous arrays explicitly.
        # NumPy ndpointer argument conversion uses ctypes.cast internally and
        # creates self-referential pointer objects on each very small call.
        library.wl_normalize.argtypes = [_ADDRESS, _ADDRESS, ctypes.c_int, ctypes.c_double,
            ctypes.c_int, _ADDRESS, ctypes.POINTER(ctypes.c_double)]
        library.wl_normalize.restype = ctypes.c_int
        library.wl_records.argtypes = [_ADDRESS, _ADDRESS, ctypes.c_int, ctypes.c_int,
            _ADDRESS, ctypes.c_int, _ADDRESS, ctypes.c_int, _ADDRESS, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), _REMAPPER]
        library.wl_records.restype = ctypes.c_int
        # The raster is an optional ABI-1 extension. A checked older library
        # remains usable for normalization/evidence without this symbol.
        raster = getattr(library, 'wl_protection_alpha', None)
        if raster is not None:
            raster.argtypes = [ctypes.c_int, ctypes.c_int, _ADDRESS, _ADDRESS]
            raster.restype = ctypes.c_int
            status['raster_available'] = True
        strict_raster = getattr(library, 'wl_protection_alpha_strict', None)
        if strict_raster is not None:
            strict_raster.argtypes = [ctypes.c_int, ctypes.c_int, _ADDRESS, _ADDRESS]
            strict_raster.restype = ctypes.c_int
            status['strict_raster_available'] = True
        _LIBRARY = library
        status.update(available=True, reason="loaded", compiler=manifest.get("compiler"))
    except FileNotFoundError:
        pass
    except (ValueError, KeyError, TypeError, OSError) as error:
        status["reason"] = str(error)
    _STATUS = status
    return dict(status)


def backend_status():
    """Initialize once before concurrent observation; never build implicitly."""
    if _STATUS is not None:
        return dict(_STATUS)
    with _LOAD_LOCK:
        return _load_backend_status()


backend_info = backend_status


def protection_alpha(shape, geometry, *, margin_px=.75, feather_px=1., end_margin_px=1.,
                     policy='expanded', inside_feather_px=.5):
    """Optional byte-exact finite raster; return None when unsupported/unbuilt.

    Inputs are checked independently of library availability. The public NumPy
    protection implementation remains the fallback and is never called here.
    ctypes.CDLL releases the GIL while the callback-free C kernel runs.
    """
    from .observations import LineGeometry
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2 or
            any(isinstance(value, (bool, np.bool_)) or
                not isinstance(value, (int, np.integer)) or value < 0 for value in shape)):
        raise ValueError('Protection shape must contain two nonnegative integers')
    rows, columns = map(int, shape)
    margins = (margin_px, feather_px, end_margin_px)
    try:
        if any(not math.isfinite(value) or value < 0 for value in margins):
            raise ValueError('Protection margins must be finite and nonnegative')
    except TypeError as error:
        raise ValueError('Protection margins must be finite and nonnegative') from error
    if policy not in ('expanded', 'strict'):
        raise ValueError('Protection policy must be expanded or strict')
    try:
        if not math.isfinite(inside_feather_px) or inside_feather_px < 0:
            raise ValueError('Inside feather must be finite and nonnegative')
    except TypeError as error:
        raise ValueError('Inside feather must be finite and nonnegative') from error
    if policy == 'strict' and any(value != 0 for value in margins):
        raise ValueError('Strict protection requires margin_px=feather_px=end_margin_px=0')
    if not isinstance(geometry, LineGeometry):
        raise ValueError('Protection geometry must be a LineGeometry')
    # Subclasses can expose dynamic properties. Do not consume any getters
    # before the caller falls back to the original NumPy evaluation sequence.
    if type(geometry) is not LineGeometry:
        return None
    try:
        # Concrete geometry owns stable values during this synchronous call.
        # Cache the exact property formulas without repeating their norms;
        # subclasses are unsupported here and retain the original NumPy path.
        point = np.asarray(geometry.p0, np.float64)
        length = geometry.length
        direction = (geometry.p1-geometry.p0)/length
        normal = np.array([-direction[1], direction[0]])
        raster_margins = (0., inside_feather_px, 0.) if policy == 'strict' else margins
        options = np.array([*point, *direction, *normal, length,
            geometry.width0, geometry.width1, *raster_margins], np.float64)
    except (TypeError, ValueError, IndexError) as error:
        raise ValueError('Invalid protection geometry') from error
    if (options.shape != (12,) or not np.isfinite(options).all() or length < 1e-6 or
            geometry.width0 <= 0 or geometry.width1 <= 0):
        raise ValueError('Invalid protection geometry')
    if max(rows, columns, rows*columns) > np.iinfo(np.int32).max:
        return None
    status = backend_status()
    capability = 'strict_raster_available' if policy == 'strict' else 'raster_available'
    if not status.get('available', False) or not status.get(capability, False):
        return None
    output = np.empty((rows, columns), np.float32)
    raster = _LIBRARY.wl_protection_alpha_strict if policy == 'strict' else _LIBRARY.wl_protection_alpha
    result = raster(rows, columns, options.ctypes.data, output.ctypes.data)
    if result == -2:
        return None
    if result != 0:
        raise RuntimeError('Native protection raster failed: ' + str(result))
    return output


def _inputs(gray, valid):
    if not backend_status()["available"]:
        return None
    gray, valid = np.asarray(gray), np.asarray(valid)
    if gray.ndim != 2 or valid.shape != gray.shape or gray.size > np.iinfo(np.int32).max:
        raise ValueError("Native evidence expects matching two-dimensional tile arrays")
    return np.ascontiguousarray(gray, dtype=np.float32), np.ascontiguousarray(valid, dtype=np.float32)


def normalize_tile(gray, valid, min_edge_contrast=3.):
    """Return enhanced bytes/dynamic/reason, or None for the Python fallback."""
    inputs = _inputs(gray, valid)
    if inputs is None:
        return None
    gray, valid = inputs
    output = np.empty(gray.shape, np.uint8)
    dynamic = ctypes.c_double()
    result = _LIBRARY.wl_normalize(gray.ctypes.data, valid.ctypes.data, gray.size,
        float(min_edge_contrast), _FLOAT64_NORMALIZATION, output.ctypes.data, ctypes.byref(dynamic))
    if result == -2:
        return None
    if result not in (0, 1, 2):
        raise RuntimeError("Native tile normalization failed: " + str(result))
    reason = ("ok", "insufficient_observed_pixels", "insufficient_local_contrast")[result]
    return (output if result == 0 else None), dynamic.value, reason


def sample_tile(gray, valid, detected_lines, *, prior, radius, along_start,
                tile_id, sample_spacing=8., search_radius=16., min_contrast=6.,
                max_pair_width=64., min_pair_overlap=24., min_segment_length=18.,
                max_angle_deg=8., min_edge_contrast=3., single_edge_max_offset=3.,
                bin_origin=0., basis=None, collect_width_samples=True):
    """Convert LSD segments to the same ordered centre/width record protocol.

    The actual installed OpenCV evaluates probes through a callback, retaining
    its interpolation and SIMD row shapes. Unusually large inputs fall back.
    Disabling width collection omits width/normal conversion after native
    evidence, while retaining identical centre and quality records.
    """
    return _sample_tile_impl(gray, valid, detected_lines, prior=prior, radius=radius,
        along_start=along_start, tile_id=tile_id, sample_spacing=sample_spacing,
        search_radius=search_radius, min_contrast=min_contrast, max_pair_width=max_pair_width,
        min_pair_overlap=min_pair_overlap, min_segment_length=min_segment_length,
        max_angle_deg=max_angle_deg, min_edge_contrast=min_edge_contrast,
        single_edge_max_offset=single_edge_max_offset, bin_origin=bin_origin,
        basis=basis, collect_width_samples=collect_width_samples)


def _sample_tile_matrix(*args, **kwargs):
    """Private live-only protocol: owned C rows, before Python record allocation."""
    return _sample_tile_impl(*args, **kwargs, _return_matrix=True)


def _sample_tile_impl(gray, valid, detected_lines, *, prior, radius, along_start,
                      tile_id, sample_spacing=8., search_radius=16., min_contrast=6.,
                      max_pair_width=64., min_pair_overlap=24., min_segment_length=18.,
                      max_angle_deg=8., min_edge_contrast=3., single_edge_max_offset=3.,
                      bin_origin=0., basis=None, collect_width_samples=True,
                      _return_matrix=False):
    if not isinstance(collect_width_samples, (bool, np.bool_)):
        raise ValueError('collect_width_samples must be boolean')
    if _return_matrix and collect_width_samples:
        raise ValueError('Compact native records require collect_width_samples=False')
    inputs = _inputs(gray, valid)
    if inputs is None:
        return None
    gray, valid = inputs
    lines = np.ascontiguousarray(detected_lines, dtype=np.float64).reshape(-1, 4)
    if len(lines) > 4096:
        return None
    direction, normal, length = ((prior.direction, prior.normal, prior.length)
        if basis is None else basis)
    options = np.array([math.tan(math.radians(max_angle_deg)), min_segment_length,
        min_edge_contrast, sample_spacing, radius, along_start, search_radius,
        min_contrast, max_pair_width, min_pair_overlap, single_edge_max_offset,
        bin_origin, *prior.p0, *direction, *normal, length, prior.width0, prior.width1], np.float64)
    if options.shape != (21,) or not np.isfinite(options).all() or min(sample_spacing, length) <= 0:
        raise ValueError("Invalid native evidence parameters")
    capacity = min(65536, max(1024, (len(lines) + 1) ** 2 * 32))
    output = np.empty((capacity, 9), np.float64)
    count = ctypes.c_int()
    # Scratch belongs to this C call, with stable addresses for every probe.
    # A stack supports same-thread nested calls as well as concurrent callers.
    context = _RemapContext(gray, valid, _STATUS['workspace_elements'])
    stack = getattr(_REMAP_STATE, 'stack', None)
    if stack is None:
        stack = _REMAP_STATE.stack = []
    stack.append(context)
    callback_error = None
    try:
        result = _LIBRARY.wl_records(gray.ctypes.data, valid.ctypes.data, *gray.shape,
            lines.ctypes.data, len(lines), options.ctypes.data, _FLOAT32_QUALITY,
            output.ctypes.data, capacity, ctypes.byref(count), _REMAP_CALLBACK)
    finally:
        # The C function has released its Scratch allocation. No callback view
        # may outlive that call, including on an interpolation error.
        if context.errors:
            callback_error = context.errors[0]
        stack.pop()
        if not stack:
            del _REMAP_STATE.stack
        context.clear()
    if callback_error is not None:
        raise RuntimeError("Native evidence interpolation callback failed") from callback_error
    if result in (-2, -4):
        return None
    if result < 0:
        raise RuntimeError("Native evidence failed: " + str(result))
    if _return_matrix:
        # Keep only emitted rows, not the large capacity allocation. This owns
        # ordinary NumPy storage, independently of C Scratch/callback views.
        return output[:result].copy(), count.value
    records = []
    width_normals = {}
    for row in output[:result]:
        paired = bool(row[8])
        if paired and collect_width_samples:
            slope = float(row[6])
            if slope not in width_normals:
                factor = 1. / math.hypot(1., slope)
                width_normals[slope] = factor, (normal - slope * direction) * factor
            factor, observed_normal = width_normals[slope]
        record = dict(point=row[:2].copy(), along=float(row[2]), offset=float(row[3]),
            quality=float(row[4]), tile_id=tile_id,
            width_px=float(row[5] * factor) if paired and collect_width_samples else None, paired=paired)
        if paired and collect_width_samples:
            record["normal"] = observed_normal.copy()
        records.append(record)
    return records, count.value
