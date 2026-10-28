"""Bounded advertisement inputs for the public synchronous renderer.

The prepared-frame adapter preserves the existing acceptance fixture's pixels:
its advertisement has *already* been warped to the frame. The projected adapter
is a different workload: immutable source artwork and live ROI-local matrices.
Neither adapter caches video, masks, camera values, or returned video frames.
The renderer must implement ImageRenderer's synchronous, independent NumPy
output contract. Its production camera/motion/blur callbacks remain unchanged.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from threading import Lock

import numpy as np

from .protection_compositing import render_with_protection


def _dimensions(shape, name, *, minimum=1):
    if len(shape) < 2 or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral)
                             or x < minimum for x in shape[:2]):
        raise ValueError(f"{name} must start with integer height,width >= {minimum}")
    return int(shape[0]), int(shape[1])


def _values(array, shape, high, name):
    if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype.kind not in "buif":
        raise ValueError(f"{name} must be a real NumPy array of shape {shape}")
    # uint8 RGB has no invalid values. For other dtypes reductions avoid several
    # full-size boolean temporaries; min/max propagate NaN and retain infinities.
    if array.dtype == np.uint8 and high == 255:
        return
    low, upper = array.min(), array.max()
    if not np.isfinite(low) or not np.isfinite(upper) or low < 0 or upper > high:
        raise ValueError(f"{name} must be finite and in [0,{high}]")


def _frame(frame):
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a nonempty HxWx3 NumPy image")
    height, width = _dimensions(frame.shape, "frame.shape")
    if frame.dtype not in (np.uint8, np.float32):
        raise ValueError("frame must be uint8 or float32")
    _values(frame, (height, width, 3), 255, "frame")
    return height, width


def _output(output, frame, private_sources):
    if not isinstance(output, np.ndarray) or output.dtype != np.uint8 or output.shape != frame.shape:
        raise ValueError("renderer must return a synchronous independent HxWx3 uint8 NumPy output")
    if np.shares_memory(output, frame) or any(np.shares_memory(output, x) for x in private_sources):
        raise ValueError("renderer violated its independent-output contract")
    # ImageRenderer already owns each output. Copying it again would add a
    # full-frame transfer without strengthening that public renderer contract.
    return output


def identity_fixture_camera(shape):
    """Acceptance-fixture camera only; never substitute this for production K."""
    height, width = _dimensions(shape, "shape")
    return {"K": np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], np.float32),
            "w2c": np.eye(4, dtype=np.float32), "dist_coeffs": np.zeros(5, np.float32)}


class PreparedFrameAdvertisement:
    """One private reusable float32 RGBA buffer, completely rewritten per call.

    Calls are synchronous and serialized. A changed frame shape replaces the
    single buffer; it does not grow a shape cache. Content revision advances on
    every submitted material, including render failures, so retrying can never
    reuse a renderer's stale upload. No borrowed buffer is returned publicly.
    """
    def __init__(self, *, max_workspace_bytes=64 * 1024 * 1024):
        if isinstance(max_workspace_bytes, bool) or not isinstance(max_workspace_bytes, Integral) or max_workspace_bytes <= 0:
            raise ValueError("max_workspace_bytes must be a positive integer")
        self._max_bytes = int(max_workspace_bytes)
        self._material = None
        self._materials = {}
        self._revision = 0
        self._allocations = 0
        self._lock = Lock()

    def workspace_info(self):
        return dict(retained_bytes=0 if self._material is None else self._material.nbytes,
                    allocations=self._allocations, content_revision=self._revision,
                    max_workspace_bytes=self._max_bytes)

    def render(self, renderer, frame, ad_bgr, ad_alpha, regions, *, frame_id,
               foreground_items=(), camera=None):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("advertisement adapter requires serial synchronous calls")
        try:
            height, width = _frame(frame)
            if isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, Integral):
                raise ValueError("frame_id must be an integer")
            if camera is not None and not isinstance(camera, Mapping):
                raise TypeError("camera must be a mapping")
            if camera is not None and not all(key in camera for key in ("K", "w2c", "dist_coeffs")):
                raise ValueError("camera must provide current K, w2c and dist_coeffs")
            if ad_bgr is not None:
                _values(ad_bgr, frame.shape, 255, "ad_bgr")
            if ad_alpha is not None:
                _values(ad_alpha, (height, width), 1, "ad_alpha")
            size = height * width * 4 * np.dtype(np.float32).itemsize
            if size > self._max_bytes:
                raise ValueError("prepared advertisement exceeds the configured workspace bound")
            if self._material is None or self._material.shape[:2] != (height, width):
                self._material = np.empty((height, width, 4), np.float32)
                self._materials = {("check", 1): self._material}
                self._allocations += 1
            material = self._material
            if ad_bgr is None:
                material[..., :3] = [210, 70, 160]
            else:
                np.copyto(material[..., :3], ad_bgr, casting="unsafe")
            if ad_alpha is None:
                material[..., 3] = 255.
            else:
                # Preserve the old (ad_alpha * 255.).astype(float32) operation's
                # computation dtype, including float16/float64 source inputs.
                np.multiply(ad_alpha, 255., out=material[..., 3],
                            dtype=np.result_type(ad_alpha, 255.), casting="unsafe")
            self._revision += 1
            data = identity_fixture_camera(frame.shape) if camera is None else dict(camera)
            data.update(frame_id=int(frame_id), imgs_raw_version=self._revision,
                        ad_params_1=[dict(ad_placement_id="check", ad_id=1,
                                          bbox=(0, 0, width, height),
                                          m_inv=np.eye(3, dtype=np.float32), transparency=1.)])
            output = render_with_protection(renderer, data, frame, self._materials, regions,
                                            foreground_items=foreground_items)
            return _output(output, frame, (material,))
        finally:
            self._lock.release()


class StaticProjectedAdvertisement:
    """Own stable artwork snapshots; read all projection/camera/mask values live.

    The content version belongs to this bank and overrides any frame-based
    ``imgs_raw_version`` in data_dict. Updating artwork is explicit and atomic;
    changing only geometry must not change its version. Source pixels are copied
    once on ingestion. This is not an animation/video-material adapter.
    """
    def __init__(self, materials, *, content_version=0):
        self._lock = Lock()
        self._materials = self._owned_materials(materials)
        self._version = self._valid_version(content_version)

    @staticmethod
    def _valid_version(version):
        if isinstance(version, bool) or not isinstance(version, (int, str)):
            raise ValueError("content_version must be an int or string")
        return version

    @staticmethod
    def _owned_materials(materials):
        if not isinstance(materials, Mapping) or not materials:
            raise ValueError("materials must be a nonempty mapping of (placement_id, ad_id) to RGBA")
        result = {}
        for key, source in materials.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("material keys must be exact (placement_id, ad_id) pairs")
            if not isinstance(source, np.ndarray) or source.ndim != 3 or source.shape[2] != 4:
                raise ValueError("material must be HxWx4")
            _dimensions(source.shape, "material.shape")
            _values(source, source.shape, 255, "material")
            owned = np.array(source, dtype=np.float32, order="C", copy=True)
            # Remain writable for PyTorch's NumPy conversion contract. These
            # arrays are private and only handed to the synchronous renderer.
            result[key] = owned
        return result

    def material_info(self):
        return dict(content_version=self._version, count=len(self._materials),
                    bytes=sum(x.nbytes for x in self._materials.values()),
                    shapes=tuple(tuple(x.shape) for x in self._materials.values()))

    def replace_materials(self, materials, *, content_version):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot replace artwork during rendering")
        try:
            version = self._valid_version(content_version)
            if version == self._version:
                raise ValueError("replacement artwork requires a changed content_version")
            owned = self._owned_materials(materials)
            self._materials, self._version = owned, version
        finally:
            self._lock.release()

    def render(self, renderer, data_dict, frame, regions, *, foreground_items=()):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("advertisement adapter requires serial synchronous calls")
        try:
            _frame(frame)
            if not isinstance(data_dict, Mapping):
                raise TypeError("data_dict must be a mapping")
            data = dict(data_dict)
            data["imgs_raw_version"] = self._version
            output = render_with_protection(renderer, data, frame, self._materials, regions,
                                            foreground_items=foreground_items)
            return _output(output, frame, tuple(self._materials.values()))
        finally:
            self._lock.release()


def project_ad_parameters(frame_shape, world_to_image, material_to_world, source_hw,
                          *, placement_id, ad_id, padding=1, transparency=1.):
    """Project one finite artwork rectangle into the current frame.

    Material pixel centers (0..W-1, 0..H-1) map through material_to_world. The
    returned m_inv maps the *clipped ROI's local* pixels back into the material,
    matching VirtualAds' existing sampling convention. No geometry is cached.
    A horizon crossing is rejected; a wholly offscreen rectangle returns None.
    """
    height, width = _dimensions(frame_shape, "frame_shape")
    source_h, source_w = _dimensions(source_hw, "source_hw", minimum=2)
    if isinstance(padding, bool) or not isinstance(padding, Integral) or padding < 0:
        raise ValueError("padding must be a nonnegative integer")
    if not np.isscalar(transparency) or not np.isfinite(transparency) or not 0 <= transparency <= 1:
        raise ValueError("transparency must be a finite scalar in [0,1]")
    matrices = []
    for name, value in (("world_to_image", world_to_image), ("material_to_world", material_to_world)):
        array = np.asarray(value, np.float64)
        if array.shape != (3, 3) or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a finite 3x3 matrix")
        matrices.append(array)
    transform = matrices[0] @ matrices[1]
    if not np.isfinite(transform).all():
        raise ValueError("nonfinite combined advertisement projection")
    corners = np.array([[0., 0., 1.], [source_w - 1., 0., 1.],
                        [source_w - 1., source_h - 1., 1.], [0., source_h - 1., 1.]])
    projected = corners @ transform.T
    z = projected[:, 2]
    tolerance = max(float(np.max(np.abs(projected))), np.finfo(np.float64).tiny) * 1e-12
    if not (np.all(z > tolerance) or np.all(z < -tolerance)):
        raise ValueError("advertisement crosses the projection horizon")
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError as error:
        raise ValueError("singular advertisement projection") from error
    xy = projected[:, :2] / z[:, None]
    x0 = max(0, int(np.floor(xy[:, 0].min())) - int(padding))
    y0 = max(0, int(np.floor(xy[:, 1].min())) - int(padding))
    x1 = min(width, int(np.ceil(xy[:, 0].max())) + 1 + int(padding))
    y1 = min(height, int(np.ceil(xy[:, 1].max())) + 1 + int(padding))
    if x0 >= x1 or y0 >= y1:
        return None
    translation = np.array([[1., 0., x0], [0., 1., y0], [0., 0., 1.]])
    local_inverse = inverse @ translation
    roi_corners = np.array([[0., 0., 1.], [x1 - x0 - 1., 0., 1.],
                            [x1 - x0 - 1., y1 - y0 - 1., 1.], [0., y1 - y0 - 1., 1.]])
    inverse_z = roi_corners @ local_inverse[2]
    inverse_tolerance = max(float(np.max(np.abs(inverse_z))), np.finfo(np.float64).tiny) * 1e-12
    if not (np.all(inverse_z > inverse_tolerance) or np.all(inverse_z < -inverse_tolerance)):
        raise ValueError("advertisement ROI crosses the inverse projection horizon")
    center = np.array([(x1 - x0 - 1.) / 2., (y1 - y0 - 1.) / 2., 1.])
    # VirtualAds divides by z+1e-8, so an arbitrary projective scale is *not*
    # harmless at its API. Canonicalize the visible ROI center denominator to
    # +1 before float32 conversion, including negative input H scales.
    local_inverse = local_inverse / float(local_inverse[2] @ center)
    with np.errstate(over="ignore", invalid="ignore"):
        local_inverse = np.asarray(local_inverse, np.float32)
    if not np.isfinite(local_inverse).all():
        raise ValueError("advertisement inverse cannot be represented as float32")
    return dict(ad_placement_id=placement_id, ad_id=ad_id, bbox=(x0, y0, x1, y1),
                m_inv=local_inverse, transparency=float(transparency),
                ad_h_w=(source_h, source_w))
