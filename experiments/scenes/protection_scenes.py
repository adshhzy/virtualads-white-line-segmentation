"""Small reproducible protection diagnostics with explicit label provenance.

The seven photographs have local visual priors, never camera or pixel GT.
Their derived frames are controlled still-image warps, not captured video.
Synthetic paint labels are independent scene coverage, not detector output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from experiments.evaluation.evaluate_synthetic import _field_texture
from white_line.integration import DEFAULT_FIELD_SEGMENTS
from white_line.observations import LineGeometry


ROOT = Path(__file__).resolve().parents[2]
SEVEN_PRIORS = ROOT / "data/protection_demo/seven_roi_priors.json"
PROTECTION_CASES = ("clean", "missing_weak_pale", "prior_bias_jitter", "zoom_cut_occlusion")
TARGET_IDS = ("center_midline", "left_penalty_front", "right_penalty_front")


@dataclass
class ProtectionFrame:
    image: np.ndarray
    scene_id: str
    frame_id: int
    timestamp_ms: float
    priors: dict
    motion_h: np.ndarray | None
    force_cut: bool
    occlusion_mask: np.ndarray
    valid_mask: np.ndarray
    paint_gt: np.ndarray | None = None
    foreground_gt: np.ndarray | None = None
    trench_gt: np.ndarray | None = None
    missing_paint_gt: np.ndarray | None = None
    pale_soil_gt: np.ndarray | None = None
    paint_under_foreground_gt: np.ndarray | None = None
    world_to_image: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def expected_line_footprint(self):
        """Expected finite line footprint, including genuinely unpainted gaps."""
        return self.trench_gt


def _settings(frames, shape, fps):
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ValueError("frames must be a positive integer")
    if len(shape) != 2 or any(isinstance(x, bool) or not isinstance(x, int) or x < 32 for x in shape):
        raise ValueError("shape must be integer height,width >=32")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")


def load_seven_roi_priors(manifest_path=None):
    path = Path(manifest_path) if manifest_path is not None else SEVEN_PRIORS
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "protection-roi-priors-v1":
        raise ValueError("unsupported local-prior manifest")
    if data.get("pixel_ground_truth_available") or data.get("calibrated_full_frame"):
        raise ValueError("Seven ROI diagnostic must not claim calibration or pixel GT")
    samples = data.get("samples")
    if not isinstance(samples, list) or len(samples) != 7:
        raise ValueError("expected exactly seven local-prior records")
    for sample in samples:
        image_path = Path(sample["image_path"])
        if image_path.is_absolute():
            raise ValueError("image_path must be relative to manifest")
        raw = (path.parent / image_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sample["image_sha256"]:
            raise ValueError(f"image checksum mismatch: {sample['id']}")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or list(image.shape[1::-1]) != sample["image_size"]:
            raise ValueError("image dimensions do not match manifest")
        points = np.asarray(sample["prior_endpoints"], float)
        widths = np.asarray(sample["prior_widths"], float)
        if points.shape != (2, 2) or widths.shape != (2,):
            raise ValueError("prior endpoints/widths have invalid shape")
        LineGeometry(points[0], points[1], *widths)
        uncertainty = sample["prior_uncertainty_px"]
        if not math.isfinite(uncertainty) or uncertainty < 0:
            raise ValueError("prior uncertainty must be finite and nonnegative")
    return data


def _prior(geometry, uncertainty):
    return {"endpoints": np.stack((geometry.p0, geometry.p1)),
            "widths": np.array([geometry.width0, geometry.width1]),
            "uncertainty_px": float(uncertainty)}


def _perturbed_prior(geometry, frame_id, phase, scale, enabled):
    if not enabled:
        return geometry, 0., 1.
    # Frozen stress input, independent of the algorithm being evaluated.
    bias = scale * (1.5 + 1.3 * math.sin(frame_id * 1.91) + .6 * math.sin(phase * 4.))
    width_scale = 1. + .12 * math.sin(frame_id * 1.37)
    offset = geometry.normal * bias
    return LineGeometry(geometry.p0 + offset, geometry.p1 + offset,
                        geometry.width0 * width_scale, geometry.width1 * width_scale), bias, width_scale


def _occluder(image, center, scale):
    """Known synthetic moving foreground, including a misleading white jersey."""
    h, w = image.shape[:2]
    x, y = np.rint(center).astype(int)
    rx, ry = max(2, round(7 * scale)), max(4, round(17 * scale))
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (x, y), (rx, ry), 0, 0, 360, 255, -1)
    image[mask != 0] = (155, 45, 25)
    jersey = (mask != 0) & (np.arange(h)[:, None] >= y - ry // 2) & (np.arange(h)[:, None] < y)
    image[jersey] = (230, 232, 231)
    return mask


def iter_seven_roi_frames(manifest_path=None, *, frames=24, fps=30., seed=20261026, derived=True):
    """Yield each original crop or a controlled derived sequence per crop.

    Known added foreground is supplied, but original photographed players have
    no semantic labels. No photographic paint/trench ground truth is invented.
    The real warp drives motion_h; injected prior error is kept separate.
    """
    path = Path(manifest_path) if manifest_path is not None else SEVEN_PRIORS
    manifest = load_seven_roi_priors(path)
    prior_digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for sample_index, sample in enumerate(manifest["samples"]):
        image_path = path.parent / sample["image_path"]
        raw = image_path.read_bytes()
        source = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        h, w = source.shape[:2]
        _settings(frames, (h, w), fps)
        base = LineGeometry(*np.asarray(sample["prior_endpoints"]), *sample["prior_widths"])
        count = frames if derived else 1
        rng = np.random.default_rng(seed + sample_index * 97)
        previous = None
        scale = min(h / 320., w / 150.)
        cut_index = max(1, round(count * .7)) if count >= 8 else -1
        scene_id = ("derived_roi_" if derived else "original_roi_") + sample["id"]
        for index in range(count):
            phase = index / max(1, count - 1)
            transform = np.eye(3)
            force_cut = bool(derived and index == cut_index)
            if derived:
                transform[:2] = cv2.getRotationMatrix2D((w / 2, h / 2), 1.3 * math.sin(phase * math.pi), 1 + .04 * phase)
                transform[0, 2] += 3.5 * scale * phase
                transform[1, 2] += 2 * scale * math.sin(phase * 4)
                if index >= cut_index > 0:
                    transform[0, 2] += 6 * scale
                    transform[1, 2] -= 4 * scale
            frame = cv2.warpPerspective(source, transform, (w, h), flags=cv2.INTER_LINEAR)
            valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), transform, (w, h), flags=cv2.INTER_NEAREST)
            if derived and index:
                gain = 1 + .035 * math.sin(phase * math.pi * 2)
                frame = np.clip(frame.astype(np.float32) * gain + rng.normal(0, .5, frame.shape), 0, 255).astype(np.uint8)
            transported = base.transformed(transform) if derived else base
            estimated, bias, width_scale = _perturbed_prior(transported, index, phase, min(1.2, scale), derived)
            occlusion = np.zeros((h, w), np.uint8)
            if derived and .3 <= phase <= .55:
                center = transported.p0 + (.35 + .2 * phase) * (transported.p1 - transported.p0)
                occlusion = _occluder(frame, center, max(.4, scale))
            motion = None if previous is None or force_cut else transform @ np.linalg.inv(previous)
            yield ProtectionFrame(frame, scene_id, index, index * 1000. / fps,
                {sample["target_id"]: _prior(estimated, sample["prior_uncertainty_px"])},
                motion, force_cut, occlusion, valid,
                metadata={"input_mode": "projected_priors", "kind": "derived_photo" if derived else "original_roi",
                          "has_pixel_gt": False, "calibrated_full_frame": False,
                          "source_file": image_path.resolve().relative_to(ROOT).as_posix(),
                          "source_sha256": sample["image_sha256"], "prior_manifest": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name,
                          "prior_manifest_sha256": prior_digest,
                          "prior_provenance": sample["prior_source"], "prior_is_ground_truth": False,
                          "original_target_identity_known": False, "known_motion_is_derived_warp": derived,
                          "source_to_frame_h": transform.tolist(), "injected_prior_normal_bias_px": bias,
                          "injected_prior_width_scale": width_scale, "cut_is_controlled_same_photo_jump": force_cut,
                          "supplied_occlusion": "only controlled added foreground; original players unlabelled",
                          "timing_source": "synthetic replay schedule, not recorded video"})
            previous = transform


def _segment_alpha(shape, geometry, samples=4):
    """Independent finite tapered-rectangle subpixel coverage rasterizer."""
    h, w = shape
    margin = max(geometry.width0, geometry.width1) / 2 + 2
    x0, y0 = np.maximum(0, np.floor(np.minimum(geometry.p0, geometry.p1) - margin)).astype(int)
    x1, y1 = np.minimum([w, h], np.ceil(np.maximum(geometry.p0, geometry.p1) + margin + 1)).astype(int)
    out = np.zeros(shape, np.float32)
    if x1 <= x0 or y1 <= y0:
        return out
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    coverage = np.zeros(xx.shape, np.float32)
    direction, normal = geometry.direction, geometry.normal
    for sy in (np.arange(samples) + .5) / samples - .5:
        for sx in (np.arange(samples) + .5) / samples - .5:
            dx, dy = xx + sx - geometry.p0[0], yy + sy - geometry.p0[1]
            fraction = (dx * direction[0] + dy * direction[1]) / geometry.length
            distance = abs(dx * normal[0] + dy * normal[1])
            width = geometry.width0 + fraction * (geometry.width1 - geometry.width0)
            coverage += ((fraction >= 0) & (fraction <= 1) & (distance <= width * .5))
    out[y0:y1, x0:x1] = coverage / (samples * samples)
    return out


def _piece(geometry, lo, hi):
    delta = geometry.p1 - geometry.p0
    width = geometry.width1 - geometry.width0
    return LineGeometry(geometry.p0 + lo * delta, geometry.p0 + hi * delta,
                        geometry.width0 + lo * width, geometry.width0 + hi * width)


def _synthetic_reference(shape, seed, difficult):
    h, w = shape
    scale = min(h / 1080., w / 1920.)
    rng = np.random.default_rng(seed)
    image = _field_texture(shape, rng, worn=difficult, feature_scale=max(.3, 3 * scale))
    ground = np.float32([[-60, -40], [60, -40], [60, 40], [-60, 40]])
    pixels = np.float32([[.15 * w, .1 * h], [.85 * w, .1 * h], [.96 * w, .94 * h], [.04 * w, .94 * h]])
    world_h = cv2.getPerspectiveTransform(ground, pixels)
    endpoints = cv2.perspectiveTransform(np.asarray(DEFAULT_FIELD_SEGMENTS)[:, :, :2].copy(), world_h)
    geometries = [LineGeometry(p[0], p[1], max(.7, 4 * scale), max(.8, 6 * scale)) for p in endpoints]
    footprint, paint = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    weak, pale = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    for number, geometry in enumerate(geometries):
        alpha = _segment_alpha(shape, geometry)
        footprint = np.maximum(footprint, alpha)
        if difficult:
            gaps = np.maximum(_segment_alpha(shape, _piece(geometry, .27, .38)),
                              _segment_alpha(shape, _piece(geometry, .72, .77)))
            alpha = np.maximum(0, alpha - gaps)
            weak[_segment_alpha(shape, _piece(geometry, .44, .66)) > 0] = 255
            center = geometry.p0 + .325 * (geometry.p1 - geometry.p0) + geometry.normal * 5 * scale
            cv2.ellipse(pale, tuple(np.rint(center).astype(int)), (max(2, round(12 * scale)), max(2, round(20 * scale))), 13, 0, 360, 255, -1)
        paint = np.maximum(paint, alpha)
        # Separate short chalk-like distractor, outside the requested line.
        a = geometry.p0 + .55 * (geometry.p1 - geometry.p0) + geometry.normal * 18 * scale
        b = a + geometry.direction * 18 * scale
        cv2.line(image, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), (170, 180, 165), max(1, round(2 * scale)), cv2.LINE_AA)
    if difficult:
        image[pale != 0] = (151, 167, 175)
    paint_color = np.full(image.shape, (228, 234, 230), np.float32)
    paint_color[weak != 0] = np.minimum(255, image[weak != 0].astype(np.float32) + np.array([22., 17., 24.]))
    image = np.clip(image.astype(np.float32) * (1 - paint[..., None]) + paint_color * paint[..., None], 0, 255).astype(np.uint8)
    missing = ((footprint > .5) & (paint < .05)).astype(np.uint8) * 255
    return image, geometries, footprint, paint, missing, pale, world_h


def iter_synthetic_protection_frames(case="missing_weak_pale", *, frames=30,
                                     shape=(1080, 1920), fps=30., seed=20261026):
    """Yield three-target full frames with independent visible paint coverage.

    trench_gt is the expected finite line footprint INCLUDING absent paint.
    It is an evaluation domain, not correct-protection GT. White jersey pixels
    belong only to foreground. A weak-reflectance painted pixel keeps its paint
    coverage label; brightness is deliberately not a proxy for truth.
    """
    if case not in PROTECTION_CASES:
        raise ValueError("unknown protection scene")
    _settings(frames, shape, fps)
    h, w = shape
    scale = min(h / 1080., w / 1920.)
    difficult = case != "clean"
    source, base, footprint, paint, missing, pale, base_h = _synthetic_reference(shape, seed, difficult)
    generator_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    previous = None
    cut_index = max(1, round(frames * .7)) if frames >= 8 and case == "zoom_cut_occlusion" else -1
    for index in range(frames):
        phase = index / max(1, frames - 1)
        zoom = 1 + (.09 if case == "zoom_cut_occlusion" else .035) * phase
        transform = np.array([[zoom, 0., (1 - zoom) * w / 2 + 10 * scale * phase],
                              [0., zoom, (1 - zoom) * h / 2 - 4 * scale * math.sin(phase * 4)], [0., 0., 1.]])
        cut = index == cut_index
        if index >= cut_index > 0:
            transform[0, 2] -= .08 * w
            transform[1, 2] += .05 * h
        image = cv2.warpPerspective(source, transform, (w, h), flags=cv2.INTER_LINEAR, borderValue=(30, 82, 36))
        def warp(value, interpolation=cv2.INTER_NEAREST):
            return cv2.warpPerspective(value, transform, (w, h), flags=interpolation)
        valid = warp(np.full(shape, 255, np.uint8))
        under = warp(paint, cv2.INTER_LINEAR).astype(np.float32)
        actual = [geometry.transformed(transform) for geometry in base]
        occlusion = np.zeros(shape, np.uint8)
        if case != "clean" and .3 <= phase <= .6:
            for geometry in actual:
                center = geometry.p0 + (.35 + .25 * phase) * (geometry.p1 - geometry.p0)
                occlusion |= _occluder(image, center, max(.3, 2.2 * scale))
        visible = under.copy()
        visible[occlusion != 0] = 0.
        priors, biases, width_scales = {}, {}, {}
        for target_id, geometry in zip(TARGET_IDS, actual):
            estimate, bias, width_scale = _perturbed_prior(geometry, index, phase, max(.3, scale), case in ("prior_bias_jitter", "zoom_cut_occlusion"))
            priors[target_id] = _prior(estimate, 4 * max(.3, scale) if difficult else max(.5, scale))
            biases[target_id], width_scales[target_id] = bias, width_scale
        motion = None if previous is None or cut else transform @ np.linalg.inv(previous)
        yield ProtectionFrame(image, "synthetic_" + case, index, index * 1000. / fps, priors,
            motion, cut, occlusion, valid, paint_gt=visible, foreground_gt=occlusion.copy(),
            trench_gt=(warp(footprint, cv2.INTER_LINEAR) > .01).astype(np.uint8) * 255,
            missing_paint_gt=warp(missing),
            pale_soil_gt=((warp(pale) != 0) & (under < .01) & (occlusion == 0)).astype(np.uint8) * 255,
            paint_under_foreground_gt=under, world_to_image=transform @ base_h,
            metadata={"input_mode": "projected_priors", "kind": "synthetic", "case": case,
                      "has_pixel_gt": True, "seed": seed, "generated_native_size": [w, h],
                      "source_file": "experiments/scenes/protection_scenes.py", "source_sha256": generator_digest,
                      "source_to_frame_h": transform.tolist(),
                      "segments_world": DEFAULT_FIELD_SEGMENTS, "injected_prior_normal_bias_px": biases,
                      "injected_prior_width_scale": width_scales, "known_motion_is_derived_warp": False,
                      "cut_semantics": "controlled abrupt camera jump in the same generated pitch" if cut else "none",
                      "gt_semantics": {"paint_gt": "visible target white-paint subpixel coverage; excludes true gaps and foreground",
                        "paint_under_foreground_gt": "target paint coverage before opaque foreground",
                        "trench_gt": "finite expected line footprint including real paint gaps; NOT correct-protection GT",
                        "missing_paint_gt": "unpainted subset of expected line footprint before foreground",
                        "pale_soil_gt": "visible bright soil material distractor, excludes painted/foreground pixels",
                        "foreground_gt": "known opaque generated foreground including white jersey"},
                      "labels_generated_independently_of_detector": True,
                      "not_real_football_validation": True})
        previous = transform
