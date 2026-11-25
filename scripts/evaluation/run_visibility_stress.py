"""Isolate segmentation sensitivity to injected geometry jitter (not a video claim)."""

from pathlib import Path as _ScriptPath
import sys as _script_sys

_SCRIPT_ROOT = _ScriptPath(__file__).resolve().parents[2]
if str(_SCRIPT_ROOT) not in _script_sys.path:
    _script_sys.path.insert(0, str(_SCRIPT_ROOT))

from pathlib import Path
import argparse
import json
from time import perf_counter

import cv2
import numpy as np

from white_line.baselines.stage12.local_evidence import LocalLineObserver as FrozenObserver
from white_line.baselines.soft_v2.pixel_temporal import fuse_confidence as frozen_fuse
from white_line.baselines.soft_v2.soft_visibility import SoftVisibilityEstimator as FrozenEstimator
from white_line.baselines.soft_v2.observations import LineGeometry as FrozenSoftGeometry
from white_line.baselines.weak_v3.pixel_temporal import fuse_confidence as weak_v3_fuse
from white_line.baselines.weak_v3.soft_visibility import SoftVisibilityEstimator as WeakV3Estimator
from white_line.baselines.weak_v3.observations import LineGeometry as WeakV3Geometry
from experiments.evaluation.evaluate_synthetic import generate_sequence, mask_iou
from experiments.evaluation.evaluate_visibility import (_verify_frozen_snapshot, FROZEN_SOFT_ROOT, FROZEN_WEAK_ROOT,
                                          METHODS, _visibility_source_hashes, along_line_metrics,
                                          aligned_mask_change, visibility_metrics, _statistics)
from experiments.legacy.observations import LineGeometry, render_band
from white_line.pixel_temporal import fuse_confidence
from white_line.soft_visibility import SoftVisibilityEstimator


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=60)
    args = parser.parse_args(argv)
    if args.frames < 8:
        parser.error('--frames must be at least 8')
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new or empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    frozen = _verify_frozen_snapshot()
    frozen_soft = _verify_frozen_snapshot(FROZEN_SOFT_ROOT)
    frozen_weak = _verify_frozen_snapshot(FROZEN_WEAK_ROOT)
    initial_hashes = _visibility_source_hashes()
    cv2.setNumThreads(1)
    sequence = generate_sequence('pan_zoom', args.frames, (384, 512), seed=20261024)
    geometries = []
    for i, sample in enumerate(sequence):
        truth = sample.geometry
        # Identical injected measurements for every visibility method.
        shift = 1.6 * np.sin(i * 2.17)
        angular = np.deg2rad(.22 * np.sin(i * 1.73))
        normal = truth.normal
        points = np.stack([truth.p0, truth.p1])
        along = (points - truth.midpoint) @ truth.direction
        points += (shift + angular * along)[:, None] * normal
        delta_width = 2.3 * np.cos(i * 1.91)
        geometries.append(LineGeometry(*points, max(1., truth.width0 + delta_width),
                                        max(1., truth.width1 + delta_width)))
    predictions, summaries = {}, {}
    for method in METHODS:
        observer = FrozenObserver()
        estimator = (FrozenEstimator() if method == 'frozen_soft_v2' else
                     WeakV3Estimator() if method == 'frozen_weak_v3' else
                     SoftVisibilityEstimator(background_mode='robust_weak') if method == 'new_robust' else
                     SoftVisibilityEstimator())
        history, old_visible, weak_age, pending = None, None, None, None
        masks, scores, rows = [], [], []
        for i, (sample, geometry) in enumerate(zip(sequence, geometries)):
            started = perf_counter()
            if method == 'frozen_stage12':
                visible = observer.visible_mask(sample.image, geometry)
                score = visible.astype(np.float32) / 255.
            else:
                geometry_class = (FrozenSoftGeometry if method == 'frozen_soft_v2' else
                                  WeakV3Geometry if method == 'frozen_weak_v3' else LineGeometry)
                supplied_geometry = geometry_class(geometry.p0, geometry.p1, geometry.width0, geometry.width1)
                evidence = estimator.compute(sample.image, supplied_geometry, uncertainty_px=1.)
                fusion = (frozen_fuse if method == 'frozen_soft_v2' else
                          weak_v3_fuse if method == 'frozen_weak_v3' else fuse_confidence)
                pending_kwargs = ({'return_pending': True, 'previous_pending': pending}
                                  if method in ('frozen_weak_v3', 'new_soft', 'new_robust') else {})
                fused = fusion(
                    evidence, previous_confidence=history, previous_mask=old_visible, previous_weak_age=weak_age,
                    motion_h=sample.motion_h if method != 'new_soft_spatial' else None,
                    dt_ms=1000 / 30., **pending_kwargs)
                score, visible, details, weak_age = fused[:4]
                if method in ('frozen_weak_v3', 'new_soft', 'new_robust'):
                    pending = fused[4]
            history, old_visible = score, visible
            elapsed = (perf_counter() - started) * 1000
            iou, intersection, union = mask_iou(visible, sample.visible_mask)
            row = dict(frame=i, pixel_stage_ms=elapsed, iou=iou,
                       recall=intersection / cv2.countNonZero(sample.visible_mask),
                       precision=intersection / max(1, cv2.countNonZero(visible)),
                       outside_geometry_pixels=int(np.count_nonzero((visible != 0) &
                                                  (render_band(visible.shape, geometry) == 0))))
            row.update(along_line_metrics(visible, sample.geometry, truth=sample.visible_mask))
            row.update(visibility_metrics(visible, sample.visible_mask))
            valid = np.full(visible.shape, 255, np.uint8)
            row.update(aligned_mask_change(masks[-1] if i else None, visible, sample.motion_h,
                       valid, valid, sequence[i - 1].visible_mask if i else None, sample.visible_mask))
            rows.append(row)
            masks.append(visible)
            scores.append(score)
        times = [r['pixel_stage_ms'] for r in rows]
        summaries[method] = dict(iou_mean=float(np.mean([r['iou'] for r in rows])),
                                 recall_mean=float(np.mean([r['recall'] for r in rows])),
                                 precision_mean=float(np.mean([r['precision'] for r in rows])),
                                 aligned_xor_over_union_mean=_statistics([r['aligned_xor_over_union'] for r in rows])['mean'],
                                 aligned_scored_pairs=sum(r['aligned_xor_over_union'] is not None for r in rows),
                                 aligned_pairs_with_missing_output=sum(bool(r['aligned_pair_output_missing']) for r in rows),
                                 missing_visible_output_frames=sum(r['missing_visible_output'] for r in rows),
                                 pixel_ms_mean=float(np.mean(times)), pixel_ms_p95=float(np.percentile(times, 95)),
                                 gt_along_coverage_fraction_mean=float(np.mean([r['gt_along_coverage_fraction'] for r in rows])),
                                 gt_along_longest_gap_px_mean=float(np.mean([r['gt_along_longest_gap_px'] for r in rows])))
        (out / (method + '.json')).write_text(json.dumps(rows, indent=2), encoding='utf-8')
        predictions[method] = masks
    truth_jitter = []
    for previous, current in zip(sequence, sequence[1:]):
        warped = cv2.warpPerspective(previous.visible_mask, current.motion_h, (512, 384), flags=cv2.INTER_NEAREST)
        truth_jitter.append(np.count_nonzero((warped != 0) ^ (current.visible_mask != 0)) /
                            max(1, np.count_nonzero((warped != 0) | (current.visible_mask != 0))))
    writer = cv2.VideoWriter(str(out / 'comparison.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30., (512 * 4, 420 * 2))
    if not writer.isOpened():
        raise RuntimeError('Could not open MP4 writer')
    try:
        for i, sample in enumerate(sequence):
            panels = []
            for name in ('input', 'frozen_weak_v3', 'new_soft', 'new_robust',
                         'visible GT', 'frozen_stage12', 'frozen_soft_v2', 'robust-v3 difference'):
                im = sample.image.copy()
                if name == 'visible GT':
                    im = cv2.cvtColor(sample.visible_mask, cv2.COLOR_GRAY2BGR)
                elif name == 'robust-v3 difference':
                    previous = predictions['frozen_weak_v3'][i] != 0
                    current = predictions['new_robust'][i] != 0
                    im[:] = 0
                    im[previous & current] = (180, 180, 180)
                    im[current & ~previous], im[previous & ~current] = (40, 220, 40), (220, 40, 220)
                elif name != 'input':
                    mask = predictions[name][i] != 0
                    im[mask] = (.5 * im[mask] + np.array([30, 245, 40]) * .5).astype(np.uint8)
                panel = np.full((420, 512, 3), 245, np.uint8)
                panel[36:] = im
                cv2.putText(panel, name, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (30, 30, 30), 1, cv2.LINE_AA)
                panels.append(panel)
            frame = np.concatenate([np.concatenate(panels[:4], axis=1), np.concatenate(panels[4:], axis=1)], axis=0)
            writer.write(frame)
            if i in (0, args.frames // 3, 2 * args.frames // 3):
                cv2.imwrite(str(out / f'frame_{i:03d}.png'), frame)
    finally:
        writer.release()
    np.savez_compressed(out / 'exact_masks.npz', truth=np.stack([s.visible_mask for s in sequence]),
                        **{k: np.stack(v) for k, v in predictions.items()})
    if initial_hashes != _visibility_source_hashes():
        raise RuntimeError('Source changed during stress evaluation; do not use partial results')
    _verify_frozen_snapshot()
    _verify_frozen_snapshot(FROZEN_SOFT_ROOT)
    _verify_frozen_snapshot(FROZEN_WEAK_ROOT)
    report = dict(description='Controlled injected measurement jitter, not real-football or end-to-end timing.',
                  shape=[384, 512], frames=args.frames, fps=30, seed=20261024,
                  perturbation=dict(center_amplitude_px=1.6, angle_amplitude_deg=.22, width_amplitude_px=2.3),
                  truth_raster_aligned_xor_over_union_mean=float(np.mean(truth_jitter)),
                  known_motion_for_fusion=True, no_oracle_occlusion=True, methods=summaries,
                  frozen_baseline=frozen, frozen_soft_v2_baseline=frozen_soft,
                  frozen_weak_v3_baseline=frozen_weak,
                  temporal_metric='Known-motion co-visible GT intersection; empty output pairs are missing, not zero jitter. This domain differs from v3 stress reports.',
                  source_sha256=initial_hashes)
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
