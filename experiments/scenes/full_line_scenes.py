"""Calibrated full-parent/child fixtures with disjoint warmup and live phases.

Only this generator owns synthetic physical paint width. Evaluation-only truth
is under metadata['truth']; callers must never pass it into a segmenter. The
seven crop adapter has no external parent pixels or physical calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from experiments.data.calibrated_data import load_calibrated_manifest, template_to_world
from experiments.evaluation.evaluate_synthetic import _field_texture
from white_line.integration import DEFAULT_FIELD_SEGMENTS
from white_line.observations import LineGeometry
from experiments.scenes.protection_scenes import (_occluder, _segment_alpha, iter_seven_roi_frames)


ROOT = Path(__file__).resolve().parents[2]
FULL_LINE_CASES = ("parent_rescue", "projection_jitter", "zoom_cut_occlusion")
TARGET_IDS = ("center_midline", "left_penalty_front", "right_penalty_front")
PARENT_SEGMENTS_WORLD = np.array([[[0., -34.], [0., 34.]],
                                [[-36., -20.16], [-36., 20.16]],
                                [[36., -20.16], [36., 20.16]]])
CHILD_SEGMENTS_WORLD = np.asarray(DEFAULT_FIELD_SEGMENTS, np.float64)[:, :, :2].copy()


@dataclass
class FullLineFrame:
    image: np.ndarray
    scene_id: str
    frame_id: int
    timestamp_ms: float
    phase: str
    world_to_image: np.ndarray | None
    parent_segments_world: np.ndarray | None
    segments_world: np.ndarray | None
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
    parent_paint_gt: np.ndarray | None = None
    parent_footprint_gt: np.ndarray | None = None
    priors: dict = field(default_factory=dict)
    parent_priors: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def expected_line_footprint(self):
        return self.trench_gt


def _validate_counts(warmup_frames, live_frames, shape, fps):
    if (isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int) or warmup_frames < 0
            or isinstance(live_frames, bool) or not isinstance(live_frames, int) or live_frames < 1):
        raise ValueError("warmup_frames must be nonnegative and live_frames positive integers")
    if len(shape) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v < 64 for v in shape):
        raise ValueError("shape must contain integer height,width >=64")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")


def _project(points, matrix):
    values = np.asarray(points, np.float64)
    return cv2.perspectiveTransform(values.reshape(-1, 1, 2), matrix).reshape(values.shape)


def _project_geometry(segment, width_metres, matrix):
    """Private generator geometry. Algorithm sees endpoints/H, never widths."""
    segment = np.asarray(segment, np.float64)
    direction = segment[1] - segment[0]
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    projected = _project(segment, matrix)
    sides = _project(np.stack((segment + .5 * width_metres * normal,
                               segment - .5 * width_metres * normal)), matrix)
    delta = projected[1] - projected[0]
    image_normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
    widths = np.abs((sides[0] - sides[1]) @ image_normal)
    return LineGeometry(projected[0], projected[1], *widths)


def _view_h(index, warmup_frames, live_frames, shape, case):
    h, w = shape
    scale_x, scale_y = w / 1920., h / 1080.
    if index < warmup_frames:
        view = min(2, index * 3 // max(1, warmup_frames))
        look_x = (0., -36., 36.)[view]
        angle = .65 * math.sin(index * .63)
        sx = 34. * (1 + .025 * math.sin(index * .47))
        sy = 12. * (1 + .03 * math.cos(index * .31))
        dy = 7 * math.sin(index * .41)
    else:
        live_index = index - warmup_frames
        phase = live_index / max(1, live_frames - 1)
        zoom = 1 + (.14 if case == "zoom_cut_occlusion" else .025) * math.sin(phase * math.pi)
        sx, sy = 22.2 * zoom, 12. * zoom
        look_x = .5 * math.sin(phase * 4)
        angle = .7 * math.sin(phase * 3.)
        dy = 8 * math.sin(phase * 4.)
        if case == "zoom_cut_occlusion" and live_index >= max(1, round(live_frames * .65)) and live_frames >= 8:
            look_x += 3.0
            angle -= 2.0
            dy += 18
    camera = np.array([[sx, 0., -sx * look_x], [0., sy, 0.], [0., .0010, 1.]])
    rotation = np.vstack((cv2.getRotationMatrix2D((0., 0.), angle, 1.), [0., 0., 1.]))
    pixels = np.array([[scale_x, 0., w / 2], [0., scale_y, h / 2 + scale_y * dy], [0., 0., 1.]])
    return pixels @ rotation @ camera


def _arc_overlay(image, matrix, width_px):
    # Non-target markings are rendered but never added to target-line labels.
    theta = np.linspace(0., 2 * math.pi, 220)
    paths = [np.column_stack((9.15 * np.cos(theta), 9.15 * np.sin(theta)))]
    angle = np.linspace(-.94, .94, 70)
    for side in (-1, 1):
        paths.append(np.column_stack((side * (41.5 - 9.15 * np.cos(angle)), 9.15 * np.sin(angle))))
    for points in paths:
        projected = _project(points, matrix)
        if np.isfinite(projected).all() and np.abs(projected).max() < 1e6:
            cv2.polylines(image, [np.rint(projected).astype(np.int32)], False,
                          (217, 225, 218), max(1, int(round(width_px))), cv2.LINE_AA)


def iter_full_line_sequence(case="parent_rescue", *, warmup_frames=18, live_frames=30,
                            shape=(1080, 1920), fps=30., seed=20261027):
    """Yield known-plane frames; live metrics must exclude all warmup frames.

    At default 1080p, warmup visits each parent for six close-view frames with
    projected paint width >=3 pixels. Live views show all three child regions.
    Live children lose paint and contrast while their outer parents stay clear.
    Supplied calibration jitter and known true image motion are independent.
    """
    if case not in FULL_LINE_CASES:
        raise ValueError("unknown full-line scene")
    _validate_counts(warmup_frames, live_frames, shape, fps)
    h, w = shape
    scale = min(h / 1080., w / 1920.)
    # Keep this physical truth private to generation and evaluation metadata.
    paint_width_metres = .12
    rng = np.random.default_rng(seed)
    texture_shape = (1600, 2400)
    texture = _field_texture(texture_shape, rng, worn=True, feature_scale=2.)
    texture_h = np.array([[20., 0., 1200.], [0., 20., 800.], [0., 0., 1.]])
    texture_h_inv = np.linalg.inv(texture_h)
    source_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    previous_true_h = None
    total = warmup_frames + live_frames
    cut_live_index = max(1, round(live_frames * .65)) if live_frames >= 8 else -1
    for index in range(total):
        phase = "warmup" if index < warmup_frames else "live"
        live_index = index - warmup_frames
        live_phase = live_index / max(1, live_frames - 1)
        true_h = _view_h(index, warmup_frames, live_frames, shape, case)
        image = cv2.warpPerspective(texture, true_h @ texture_h_inv, (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REFLECT_101)
        parents = [_project_geometry(segment, paint_width_metres, true_h) for segment in PARENT_SEGMENTS_WORLD]
        children = [_project_geometry(segment, paint_width_metres, true_h) for segment in CHILD_SEGMENTS_WORLD]
        parent_footprint, child_footprint = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        parent_paint, child_paint = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        missing, pale = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
        paint_color = np.full((h, w, 3), (233, 238, 234), np.float32)
        yy, xx = np.indices(shape, dtype=np.float32)
        for parent, child in zip(parents, children):
            parent_alpha = _segment_alpha(shape, parent)
            child_alpha = _segment_alpha(shape, child)
            parent_footprint = np.maximum(parent_footprint, parent_alpha)
            child_footprint = np.maximum(child_footprint, child_alpha)
            fraction = ((xx - child.p0[0]) * child.direction[0] + (yy - child.p0[1]) * child.direction[1]) / child.length
            if phase == "live":
                within = (fraction >= 0) & (fraction <= 1)
                gaps = (((fraction >= .13) & (fraction <= .43)) | ((fraction >= .59) & (fraction <= .86))) & within
                remove = gaps & (child_alpha > 0)
                parent_alpha[remove] = 0.
                child_alpha[remove] = 0.
                missing[remove] = 255
                # Remaining child paint can look narrower/softer without
                # changing the nominal physical width of intact outer paint.
                edge_loss = ((fraction > .45) & (fraction < .56)
                             & (np.abs((xx - child.p0[0]) * child.normal[0] + (yy - child.p0[1]) * child.normal[1]) > child.width * .30))
                parent_alpha[edge_loss & (child_alpha > 0)] = 0.
                child_alpha[edge_loss] = 0.
                weak_domain = within & (child_alpha > 0)
                contrast = 17. + 6. * math.sin(live_phase * 5.)
                paint_color[weak_domain] = np.minimum(255., image[weak_domain].astype(np.float32) + contrast)
                soil_point = child.p0 + .28 * (child.p1 - child.p0) + child.normal * 3 * scale
                cv2.ellipse(pale, tuple(np.rint(soil_point).astype(int)),
                            (max(2, round(8 * scale)), max(2, round(13 * scale))), 9, 0, 360, 255, -1)
            parent_paint = np.maximum(parent_paint, parent_alpha)
            child_paint = np.maximum(child_paint, child_alpha)
        missing = ((child_footprint > .5) & (child_paint < .01)).astype(np.uint8) * 255
        image[pale != 0] = (153, 164, 171)
        _arc_overlay(image, true_h, max(1., 2 * scale))
        image = np.clip(image.astype(np.float32) * (1 - parent_paint[..., None]) + paint_color * parent_paint[..., None], 0, 255).astype(np.uint8)
        foreground = np.zeros(shape, np.uint8)
        if phase == "live" and case == "zoom_cut_occlusion" and .25 <= live_phase <= .58:
            for child in children:
                point = child.p0 + (.36 + .15 * live_phase) * (child.p1 - child.p0)
                foreground |= _occluder(image, point, max(.3, 1.6 * scale))
        visible_child, visible_parent = child_paint.copy(), parent_paint.copy()
        visible_child[foreground != 0] = 0.
        visible_parent[foreground != 0] = 0.
        input_h = true_h.copy()
        bias, angle_error = 0., 0.
        if phase == "live" and case in ("projection_jitter", "zoom_cut_occlusion"):
            bias = scale * (1.7 + 1.2 * math.sin(live_index * 1.63))
            angle_error = .13 * math.sin(live_index * 1.31)
            error = np.vstack((cv2.getRotationMatrix2D((w / 2, h / 2), angle_error, 1.), [0., 0., 1.]))
            error[0, 2] += bias
            error[1, 2] += .4 * scale * math.cos(live_index * .83)
            input_h = error @ true_h
        force_cut = bool(phase == "live" and case == "zoom_cut_occlusion" and live_index == cut_live_index)
        motion = None if previous_true_h is None or force_cut else true_h @ np.linalg.inv(previous_true_h)
        truth = {"physical_width_m": paint_width_metres,
                 "world_to_image": true_h.tolist(),
                 "parent_endpoints_px": [[g.p0.tolist(), g.p1.tolist()] for g in parents],
                 "parent_widths_px": [[g.width0, g.width1] for g in parents],
                 "child_endpoints_px": [[g.p0.tolist(), g.p1.tolist()] for g in children],
                 "child_widths_px": [[g.width0, g.width1] for g in children]}
        yield FullLineFrame(image=image, scene_id="synthetic_full_line_" + case, frame_id=index,
            timestamp_ms=index * 1000. / fps, phase=phase, world_to_image=input_h,
            parent_segments_world=PARENT_SEGMENTS_WORLD.copy(), segments_world=CHILD_SEGMENTS_WORLD.copy(),
            motion_h=motion, force_cut=force_cut, occlusion_mask=foreground,
            valid_mask=np.full(shape, 255, np.uint8), paint_gt=visible_child,
            foreground_gt=foreground.copy(), trench_gt=(child_footprint > 0).astype(np.uint8) * 255,
            missing_paint_gt=missing, pale_soil_gt=((pale != 0) & (parent_paint == 0) & (foreground == 0)).astype(np.uint8) * 255,
            paint_under_foreground_gt=child_paint, parent_paint_gt=visible_parent,
            parent_footprint_gt=(parent_footprint > 0).astype(np.uint8) * 255,
            metadata={"kind": "synthetic", "case": case, "input_mode": "calibrated_full_parent",
                      "phase": phase, "score_live_only": True, "warmup_frames": warmup_frames,
                      "width_session_id": "synthetic_full_line_" + case,
                      "live_frame_index": live_index if phase == "live" else None,
                      "parent_support": "full finite parent visible where inside image",
                      "source_file": "experiments/scenes/full_line_scenes.py", "source_sha256": source_digest,
                      "seed": seed, "truth": truth, "truth_is_evaluation_only": True,
                      "injected_calibration_translation_px": bias, "injected_calibration_angle_degrees": angle_error,
                      "motion_h_source": "true generated camera motion, independent of injected calibration jitter",
                      "warmup_view_target": TARGET_IDS[min(2, index * 3 // max(1, warmup_frames))] if phase == "warmup" else None,
                      "gt_semantics": {"paint_gt": "visible CHILD paint coverage, excludes missing paint and foreground",
                        "parent_paint_gt": "visible finite PARENT paint coverage, includes child where painted",
                        "trench_gt": "expected CHILD footprint including real paint gaps; not correct-protection GT",
                        "parent_footprint_gt": "expected finite PARENT footprint including gaps",
                        "missing_paint_gt": "true absent paint inside child footprint before foreground"},
                      "labels_generated_independently_of_detector": True, "not_real_football_validation": True})
        previous_true_h = true_h


def iter_seven_full_line_frames(manifest_path=None, *, warmup_frames=18, live_frames=30,
                                fps=30., seed=20261027, derived=True):
    """Crop-only adapter: parent equals child, with no fabricated outside image."""
    _validate_counts(warmup_frames, live_frames, (64, 64), fps)
    for sample in iter_seven_roi_frames(manifest_path, frames=warmup_frames + live_frames,
                                        fps=fps, seed=seed, derived=derived):
        phase = "warmup" if derived and sample.frame_id < warmup_frames else "live"
        metadata = dict(sample.metadata)
        metadata.update({"phase": phase, "score_live_only": True, "parent_support": "cropped-no-parent-support",
                         "width_session_id": sample.scene_id,
                         "physical_width_ground_truth_available": False,
                         "physical_calibration_available": False, "parent_prior_equals_child": True})
        # Full-line protocol holds the original visual width and transports it
        # with known image scale; do not add an independent width perturbation.
        width_jitter = float(sample.metadata.get("injected_prior_width_scale", 1.))
        priors = {key: {**prior, "widths": np.asarray(prior["widths"]).copy() / width_jitter}
                  for key, prior in sample.priors.items()}
        metadata["injected_prior_width_scale"] = 1.
        metadata["pixel_width_source"] = "frozen visual crop prior transported with image warp; no extra width jitter"
        # No geometry beyond the existing crop is inferred or manufactured.
        parent_priors = {key: {name: value.copy() if isinstance(value, np.ndarray) else value
                               for name, value in prior.items()} for key, prior in priors.items()}
        yield FullLineFrame(image=sample.image, scene_id=sample.scene_id, frame_id=sample.frame_id,
            timestamp_ms=sample.timestamp_ms, phase=phase, world_to_image=None,
            parent_segments_world=None, segments_world=None, motion_h=sample.motion_h,
            force_cut=sample.force_cut, occlusion_mask=sample.occlusion_mask, valid_mask=sample.valid_mask,
            priors=priors, parent_priors=parent_priors, metadata=metadata)


def _parents_from_template(template_size):
    length, width = map(float, template_size)
    cy = width / 2
    source = np.array([[[length / 2, 0.], [length / 2, width]],
                       [[18., cy - 22.], [18., cy + 22.]],
                       [[length - 18., cy - 22.], [length - 18., cy + 22.]]])
    return _project(source, template_to_world(template_size))


def iter_real_full_line_frames(manifest_path, *, warmup_frames=10):
    """Adapt downloaded annotated broadcasts without adding new annotations."""
    if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int) or warmup_frames < 0:
        raise ValueError("warmup_frames must be a nonnegative integer")
    path = Path(manifest_path)
    manifest = load_calibrated_manifest(path, verify_images=True)
    parents = _parents_from_template(manifest["source_template"]["size_yards"])
    children = np.asarray(manifest["segments_world"], np.float64)[:, :, :2]
    indices, previous = {}, {}
    for sample in manifest["frames"]:
        scene = sample["scene_id"]
        index = indices.get(scene, 0)
        indices[scene] = index + 1
        raw = (path.parent / sample["image_path"]).read_bytes()
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        matrix = np.asarray(sample["world_to_image"], np.float64)
        motion = None if scene not in previous else matrix @ np.linalg.inv(previous[scene])
        previous[scene] = matrix
        phase = "warmup" if index < warmup_frames else "live"
        yield FullLineFrame(image=image, scene_id=scene, frame_id=sample["frame_id"],
            timestamp_ms=sample["timestamp_ms"], phase=phase, world_to_image=matrix,
            parent_segments_world=parents.copy(), segments_world=children.copy(),
            motion_h=motion, force_cut=False, occlusion_mask=np.zeros(image.shape[:2], np.uint8),
            valid_mask=np.full(image.shape[:2], 255, np.uint8),
            metadata={"kind": "real_contiguous_broadcast_frames", "input_mode": "calibrated_full_parent",
                      "phase": phase, "score_live_only": True, "parent_support": "annotated full-frame parent geometry; appearance may be occluded",
                      "width_session_id": scene,
                      "has_pixel_gt": False, "physical_width_ground_truth_available": False,
                      "source_file": sample["image_path"], "source_sha256": sample["image_sha256"],
                      "source_url": sample["source_url"], "source_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "timing_source": manifest.get("timing_source"), "replay_fps": manifest.get("replay_fps"),
                      "source_template": manifest["source_template"],
                      "motion_h_source": "successive published homography annotations, not independently measured image motion",
                      "occlusion_source": "none available; zero mask is not a claim that no players exist"})
