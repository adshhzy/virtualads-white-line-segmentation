"""Optional audited C kernels; loading never compiles or changes the environment.

Run ``scripts/build_native_lsd.py`` explicitly to build the local binary. The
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


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_backend_status():
    """Load once after checking source, binary, platform and ABI fingerprints."""
    global _LIBRARY, _STATUS
    if _STATUS is not None:
        return dict(_STATUS)
    status = dict(available=False, reason="not_built", abi=1,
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
                bin_origin=0., basis=None):
    """Convert LSD segments to the same ordered centre/width record protocol.

    The actual installed OpenCV evaluates probes through a callback, retaining
    its interpolation and SIMD row shapes. Unusually large inputs fall back.
    """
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
    errors = []
    planes = (gray, valid)
    # Scratch belongs to this C call, with stable addresses for every probe.
    # Reuse pointer wrappers and shaped views; rebuilding ctypes metadata for
    # every edge would dominate the very small OpenCV remaps.
    flat_buffers = None
    shaped_buffers = {}
    workspace_elements = _STATUS["workspace_elements"]
    workspace_buffer_type = ctypes.c_float * workspace_elements

    @_REMAPPER
    def remap(plane, rows, columns, map_x, map_y, destination):
        nonlocal flat_buffers
        try:
            shape = (rows, columns)
            if shape not in shaped_buffers:
                if flat_buffers is None:
                    # ctypeslib.as_array(pointer) internally casts the pointer,
                    # adding a self-reference to its _objects dict. Three such
                    # cycles per tile unnecessarily exercise generational GC.
                    # These C-call-owned buffers need no pointer ownership;
                    # from_address has _objects=None and the views stay local.
                    flat_buffers = tuple(np.ndarray((workspace_elements,), np.float32,
                        buffer=workspace_buffer_type.from_address(ctypes.addressof(pointer.contents)))
                        for pointer in (map_x, map_y, destination))
                shaped_buffers[shape] = tuple(buffer[:rows*columns].reshape(shape) for buffer in flat_buffers)
            mx, my, dst = shaped_buffers[shape]
            cv2.remap(planes[plane], mx, my, cv2.INTER_LINEAR, dst=dst,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            return 0
        except BaseException as error:
            errors.append(error)
            return -1

    try:
        result = _LIBRARY.wl_records(gray.ctypes.data, valid.ctypes.data, *gray.shape,
            lines.ctypes.data, len(lines), options.ctypes.data, _FLOAT32_QUALITY,
            output.ctypes.data, capacity, ctypes.byref(count), remap)
    finally:
        # The C function has released its Scratch allocation. No callback view
        # may outlive that call, including on an interpolation error.
        shaped_buffers.clear()
        flat_buffers = None
        del remap
    if errors:
        raise RuntimeError("Native evidence interpolation callback failed") from errors[0]
    if result in (-2, -4):
        return None
    if result < 0:
        raise RuntimeError("Native evidence failed: " + str(result))
    records = []
    width_normals = {}
    for row in output[:result]:
        paired = bool(row[8])
        if paired:
            slope = float(row[6])
            if slope not in width_normals:
                factor = 1. / math.hypot(1., slope)
                width_normals[slope] = factor, (normal - slope * direction) * factor
            factor, observed_normal = width_normals[slope]
        record = dict(point=row[:2].copy(), along=float(row[2]), offset=float(row[3]),
            quality=float(row[4]), tile_id=tile_id,
            width_px=float(row[5] * factor) if paired else None, paired=paired)
        if paired:
            record["normal"] = observed_normal.copy()
        records.append(record)
    return records, count.value
