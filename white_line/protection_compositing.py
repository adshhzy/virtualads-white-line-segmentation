"""Pass line protection to VirtualAds without repainting or double feathering.

Protection alpha is a weight for retaining the *current original video*: one
preserves its colour, including damaged paint, dirt and foreground objects;
zero allows the advertisement. It is not white-paint confidence. Inputs here
are CPU NumPy arrays; GPU rendering remains an optional, lazily imported
``virtualads.ImageRenderer`` dependency. Production camera/blur callbacks stay
with the caller's owner, and this module never substitutes demonstration ones.
"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np


_ATTACHMENT_MARKER = '_white_line_protection_attachment_v1'


def _copy_item(bbox, alpha, name):
    if not isinstance(bbox, (tuple, list, np.ndarray)) or len(bbox) != 4:
        raise ValueError(f"{name}.bbox must contain four integer xyxy coordinates")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
           for value in bbox):
        raise ValueError(f"{name}.bbox coordinates must be integers")
    x0, y0, x1, y1 = map(int, bbox)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"{name}.bbox must have positive width and height")
    if (not isinstance(alpha, np.ndarray) or alpha.ndim != 2
            or alpha.shape != (y1 - y0, x1 - x0)
            or alpha.dtype.kind not in "buif"):
        raise ValueError(f"{name} alpha must be a real NumPy HxW array matching bbox")
    if (not np.isfinite(alpha).all() or np.any(alpha < 0) or np.any(alpha > 1)):
        raise ValueError(f"{name} alpha must be finite and in [0,1]; no 0..255 conversion")
    return {"bbox": (x0, y0, x1, y1),
            "mask": np.array(alpha, dtype=np.float32, order="C", copy=True)}


def _copy_foreground(items):
    if not isinstance(items, (tuple, list)):
        raise TypeError("foreground_items must be a list/tuple of bbox/mask mappings")
    copied = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping) or "bbox" not in item or "mask" not in item:
            raise ValueError("foreground items require bbox and normalized mask")
        copied.append(_copy_item(item["bbox"], item["mask"], f"foreground_items[{index}]"))
    return copied


def protection_mask_items(regions, *, foreground_items=()):
    """Return independent normalized bbox/mask entries for the renderer.

    A region is an object or mapping with ``bbox`` and ``protection_alpha``.
    ``protection_alpha=None`` denotes an unavailable target and is skipped.
    Right/bottom bbox coordinates are exclusive; offscreen crop portions are
    clipped by the consumer, never resized. Each foreground item uses the
    renderer's ``{'bbox': ..., 'mask': alpha}`` convention, with values in [0,1].
    Consumers union all entries by maximum. Foreground is added as protection,
    never subtracted from the line, and this function performs no feathering.
    """
    if not isinstance(regions, (tuple, list)):
        raise TypeError("regions must be a list/tuple of projected region results")
    items = []
    for index, region in enumerate(regions):
        if isinstance(region, Mapping):
            if "protection_alpha" not in region:
                raise ValueError("region must provide protection_alpha, not visible_mask")
            bbox, alpha = region.get("bbox"), region["protection_alpha"]
        else:
            if not hasattr(region, "protection_alpha"):
                raise ValueError("region must provide protection_alpha, not visible_mask")
            bbox, alpha = getattr(region, "bbox", None), region.protection_alpha
        if alpha is None:
            continue
        items.append(_copy_item(bbox, alpha, f"regions[{index}]"))
    items.extend(_copy_foreground(foreground_items))
    return items


def attach_protection(data_dict, regions, *, foreground_items=(), reject_repeated=False):
    """Copy a render dictionary and append line/foreground protection entries.

    Existing ``mask_coor_list`` entries are preserved and independently copied.
    Other render data (camera, advertisements) retains the caller's ordinary
    references. Call once for each new frame; do not feed the returned mapping
    recursively back into this function or old line entries would accumulate.
    Set ``reject_repeated=True`` on each attachment in a strict integration to
    mark the returned dictionary and reject feeding it back into this helper.
    The compatible default does not add metadata or alter existing callers.
    """
    if not isinstance(data_dict, Mapping):
        raise TypeError("data_dict must be a mapping")
    if not isinstance(reject_repeated, bool):
        raise TypeError('reject_repeated must be boolean')
    if reject_repeated and _ATTACHMENT_MARKER in data_dict:
        raise ValueError('Protection already attached; use the current original frame dictionary')
    output = dict(data_dict)
    existing = _copy_foreground(data_dict.get("mask_coor_list", ()))
    output["mask_coor_list"] = existing + protection_mask_items(
        regions, foreground_items=foreground_items)
    if reject_repeated:
        output[_ATTACHMENT_MARKER] = {'frame_id': data_dict.get('frame_id')}
    return output


def compose_protection_alpha(frame_shape, items):
    """CPU reference max-union of normalized masks in actual frame coordinates."""
    if (len(frame_shape) < 2 or any(isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral) or value <= 0 for value in frame_shape[:2])):
        raise ValueError("frame_shape must contain positive integer height,width")
    height, width = map(int, frame_shape[:2])
    result = np.zeros((height, width), np.float32)
    for item in _copy_foreground(items):
        x0, y0, x1, y1 = item["bbox"]
        left, top, right, bottom = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
        if left >= right or top >= bottom:
            continue
        patch = item["mask"][top - y0:bottom - y0, left - x0:right - x0]
        np.maximum(result[top:bottom, left:right], patch,
                   out=result[top:bottom, left:right])
    return result


def _validate_frames(original, rendered):
    if (not isinstance(original, np.ndarray) or not isinstance(rendered, np.ndarray)
            or original.shape != rendered.shape or original.ndim != 3
            or original.shape[2] != 3 or min(original.shape[:2]) < 1
            or original.dtype not in (np.uint8, np.float32)
            or rendered.dtype not in (np.uint8, np.float32)):
        raise ValueError("original/rendered must match nonempty HxWx3 uint8/float32 frames")
    if (not np.isfinite(original).all() or not np.isfinite(rendered).all()
            or np.any(original < 0) or np.any(original > 255)
            or np.any(rendered < 0) or np.any(rendered > 255)):
        raise ValueError("frame colour values must be finite and in [0,255]")


def composite_reference(original, rendered, protection_alpha):
    """CPU demonstration/reference of the final original-preservation blend.

    ``rendered`` is the otherwise finished ad composite in the same channel
    order as ``original``. uint8 inputs produce uint8 output by truncation,
    matching the renderer's final conversion. float32 inputs keep float32 for
    arithmetic checks before quantization. No colours or geometry are invented.
    """
    _validate_frames(original, rendered)
    height, width = original.shape[:2]
    alpha = _copy_item((0, 0, width, height), protection_alpha, "protection_alpha")["mask"]
    values = (original.astype(np.float32) * alpha[..., None]
              + rendered.astype(np.float32) * (1. - alpha[..., None]))
    if original.dtype == np.uint8 and rendered.dtype == np.uint8:
        return np.clip(values, 0, 255).astype(np.uint8)
    return values


def composite_ad(frame_bgr, ad_bgr, ad_alpha, protection_alpha, foreground_mask=None):
    """CPU reference overlay with one final quantization, for review/evaluation.

    Advertisement colours and alpha are already warped into frame coordinates.
    All three weights are normalized [0,1] NumPy HxW arrays; foreground is a
    protection weight and is unioned by maximum, never subtracted. Returns
    ``(uint8_composite, effective_ad_alpha_float32)``. This helper is a reference
    compositor, not a replacement for the production renderer's warping,
    distortion, advertisement blur, material routing or GPU execution.
    """
    _validate_frames(frame_bgr, ad_bgr)
    height, width = frame_bgr.shape[:2]
    bbox = (0, 0, width, height)
    ad_weight = _copy_item(bbox, ad_alpha, "ad_alpha")["mask"]
    protection = _copy_item(bbox, protection_alpha, "protection_alpha")["mask"]
    if foreground_mask is not None:
        foreground = _copy_item(bbox, foreground_mask, "foreground_mask")["mask"]
        np.maximum(protection, foreground, out=protection)
    frame = frame_bgr.astype(np.float32)
    rendered = ad_bgr.astype(np.float32) * ad_weight[..., None] + frame * (1. - ad_weight[..., None])
    result = frame * protection[..., None] + rendered * (1. - protection[..., None])
    return np.clip(result, 0, 255).astype(np.uint8), ad_weight * (1. - protection)


def make_protection_renderer(owner, base_options=None, *, device="cuda:0", **kwargs):
    """Construct the public GPU renderer once, disabling its second feather pass.

    Supply the production owner's existing camera-motion/Gaussian callbacks.
    Already-feathered line/foreground alpha is unioned unchanged. Importing this
    module alone does not import Torch or require the separate VirtualAds repo.
    """
    if "mask_radius" in kwargs:
        raise ValueError("protection alpha is already feathered; mask_radius is fixed to 0")
    from virtualads import ImageRenderer
    return ImageRenderer(owner, base_options, device=device, mask_radius=0, **kwargs)


def render_with_protection(renderer, data_dict, frame, imgs_raw, regions, *, foreground_items=(),
                           reject_repeated=False):
    """Render through ImageRenderer.render_img with one normalized protection union.

    Initialize the renderer with :func:`make_protection_renderer`, then reuse it
    serially. Independent foreground must cover the whole object; the line band
    only preserves object pixels that happen to overlap its narrow footprint.
    """
    if getattr(getattr(renderer, "mask_builder", None), "radius", None) != 0:
        raise ValueError("already-feathered protection requires ImageRenderer mask_radius=0")
    prepared = attach_protection(data_dict, regions, foreground_items=foreground_items,
                                 reject_repeated=reject_repeated)
    return renderer.render_img(prepared, frame, imgs_raw)
