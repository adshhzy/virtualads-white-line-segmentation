"""Adapters for published ground-plane homographies, not camera estimation.

WC14's original homography maps image pixels to a 115 x 74 yard template.
TS-WorldCup's released KpSFR convention is 114.83 x 74.37 yards.  Both are
converted to an explicit, centred 105 x 68 coordinate chart.  This chart is
an anisotropic normalization, not an assertion that one yard is 105/115 m.
Target segments undergo the same transform as the homography.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


TARGET_IDS = ("center_midline", "left_penalty_front", "right_penalty_front")
WC14_TEMPLATE_YARDS = (115.0, 74.0)
TS_WORLDCUP_TEMPLATE_YARDS = (114.83, 74.37)


def template_to_world(template_size=WC14_TEMPLATE_YARDS):
    """Map top-left-origin yard-template coordinates to the centred chart."""
    size = np.asarray(template_size, dtype=np.float64)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("template_size must contain two finite positive values")
    length, width = size
    return np.array([[105.0 / length, 0.0, -52.5],
                     [0.0, 68.0 / width, -34.0], [0.0, 0.0, 1.0]])


def validate_homography(matrix):
    """Validate and scale an invertible 3 x 3 finite projective transform."""
    h = np.asarray(matrix, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all():
        raise ValueError("homography must be a finite 3 x 3 matrix")
    scale = np.max(np.abs(h))
    if scale == 0:
        raise ValueError("homography is singular")
    h = h / scale
    if np.linalg.matrix_rank(h) < 3:
        raise ValueError("homography is singular")
    return h / h[2, 2] if abs(h[2, 2]) > 1e-12 else h


def image_to_template_as_world_to_image(image_to_template, template_size=WC14_TEMPLATE_YARDS):
    """Convert released image->template H to centred-world->image H."""
    h = validate_homography(image_to_template)
    return validate_homography(np.linalg.inv(template_to_world(template_size) @ h))


def template_target_segments(template_size=WC14_TEMPLATE_YARDS):
    """Three finite target segments in the source yard template.

    Centre circle radius: 10 yards. Penalty line: 18 yards from goal;
    penalty mark: 12 yards. Its 10 yard arc intersects the line at +/-8 yards.
    These source-coordinate targets deliberately are not the production
    DEFAULT_FIELD_SEGMENTS, whose metre convention is different.
    """
    template_to_world(template_size)  # validate
    length, width = map(float, template_size)
    cy = width / 2.0
    return np.array([[[length / 2.0, cy - 10.0], [length / 2.0, cy + 10.0]],
                     [[18.0, cy - 8.0], [18.0, cy + 8.0]],
                     [[length - 18.0, cy - 8.0], [length - 18.0, cy + 8.0]]])


def target_segments_world(template_size=WC14_TEMPLATE_YARDS):
    """Return (3,2,3) target endpoints transformed with the source chart."""
    points = template_target_segments(template_size)
    xy = cv2.perspectiveTransform(points, template_to_world(template_size))
    return np.concatenate([xy, np.zeros((3, 2, 1))], axis=2)


def resized_world_to_image(world_to_image, original_size, output_size):
    """Apply OpenCV resize's half-pixel centre convention to calibration.

    A 720p source replayed at 1080p is resampled data, never native 1080p.
    """
    original = np.asarray(original_size, dtype=np.float64)
    output = np.asarray(output_size, dtype=np.float64)
    if (original.shape != (2,) or output.shape != (2,)
            or not np.isfinite(original).all() or not np.isfinite(output).all()
            or np.any(original <= 0) or np.any(output <= 0)):
        raise ValueError("sizes must each contain positive finite width, height")
    sx, sy = output / original
    pixel_map = np.array([[sx, 0.0, (sx - 1.0) / 2.0],
                          [0.0, sy, (sy - 1.0) / 2.0], [0.0, 0.0, 1.0]])
    return validate_homography(pixel_map @ validate_homography(world_to_image))


def load_calibrated_manifest(path, *, verify_images=False):
    """Load and validate a replay manifest, preserving provenance fields.

    Paths remain relative to the manifest. Static samples must have distinct
    scene IDs; contiguous frames share a scene and strictly increasing times.
    This function does not infer a homography or accept missing calibration.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "calibrated-roi-v1":
        raise ValueError("unsupported calibrated manifest schema")
    segments = np.asarray(data.get("segments_world"), dtype=np.float64)
    if segments.shape != (3, 2, 3) or not np.isfinite(segments).all():
        raise ValueError("segments_world must be finite with shape (3,2,3)")
    if np.any(np.abs(segments[:, :, 2]) > 1e-9):
        raise ValueError("ground-plane segments must have z=0")
    if data.get("target_ids") != list(TARGET_IDS):
        raise ValueError("target_ids must use the three stable target identities")
    frames = data.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("manifest must contain frames")
    last_time = {}
    last_id = {}
    identities = set()
    for frame in frames:
        required = ("image_path", "world_to_image", "image_size", "scene_id", "frame_id",
                    "timestamp_ms", "calibration_source", "source_url", "image_sha256")
        if not isinstance(frame, dict) or any(key not in frame for key in required):
            raise ValueError("frame is missing required calibration/provenance fields")
        validate_homography(frame["world_to_image"])
        size = np.asarray(frame["image_size"])
        if (size.shape != (2,) or not np.issubdtype(size.dtype, np.integer)
                or np.any(size <= 0)):
            raise ValueError("image_size must be positive integer [width,height]")
        time = float(frame["timestamp_ms"])
        frame_id = frame["frame_id"]
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        scene = str(frame["scene_id"])
        identity = (scene, str(frame["frame_id"]))
        if (not scene or identity in identities or not np.isfinite(time) or time < 0
                or (scene in last_time and (time <= last_time[scene] or frame_id <= last_id[scene]))):
            raise ValueError("frame identities/times must be unique and increasing per scene")
        identities.add(identity)
        last_time[scene] = time
        last_id[scene] = frame_id
        sha = frame["image_sha256"]
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("image_sha256 must contain a lowercase SHA256 digest")
        image_path = Path(frame["image_path"])
        if image_path.is_absolute():
            raise ValueError("image_path must be relative to its manifest")
        if verify_images:
            raw = (path.parent / image_path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"image checksum mismatch: {image_path}")
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None or list(image.shape[1::-1]) != list(size):
                raise ValueError(f"image dimensions mismatch: {image_path}")
            if "original_homography_path" in frame:
                source_path = Path(frame["original_homography_path"])
                if source_path.is_absolute():
                    raise ValueError("original_homography_path must be relative")
                source_raw = (path.parent / source_path).read_bytes()
                if hashlib.sha256(source_raw).hexdigest() != frame.get("original_homography_sha256"):
                    raise ValueError(f"original homography checksum mismatch: {source_path}")
    return data
