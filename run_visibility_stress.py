"""Isolate segmentation sensitivity to injected geometry jitter (not a video claim)."""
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
from white_line.evaluate_synthetic import generate_sequence, mask_iou
from white_line.evaluate_visibility import (_verify_frozen_snapshot, FROZEN_SOFT_ROOT,
                                          _visibility_source_hashes, along_line_metrics)
from white_line.observations import LineGeometry, render_band
from white_line.pixel_temporal import fuse_confidence
from white_line.soft_visibility import SoftVisibilityEstimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=60)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new or empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    frozen = _verify_frozen_snapshot()
    frozen_soft = _verify_frozen_snapshot(FROZEN_SOFT_ROOT)
    initial_hashes = _visibility_source_hashes()
    cv2.setNumThreads(1)
    sequence = generate_sequence('pan_zoom', args.frames, (384, 512), seed=20261024)
    geometries = []
    for i, sample in enumerate(sequence):
        truth = sample.geometry
        # Identical injected measurements for all four visibility methods.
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
    for method in ('frozen_stage12', 'frozen_soft_v2', 'new_soft', 'new_soft_spatial'):
        observer = FrozenObserver()
        estimator = FrozenEstimator() if method == 'frozen_soft_v2' else SoftVisibilityEstimator()
        history, old_visible, weak_age, pending = None, None, None, None
        masks, scores, rows = [], [], []
        for i, (sample, geometry) in enumerate(zip(sequence, geometries)):
            started = perf_counter()
            if method == 'frozen_stage12':
                visible = observer.visible_mask(sample.image, geometry)
                score = visible.astype(np.float32) / 255.
            else:
                supplied_geometry = (FrozenSoftGeometry(geometry.p0, geometry.p1, geometry.width0, geometry.width1)
                                     if method == 'frozen_soft_v2' else geometry)
                evidence = estimator.compute(sample.image, supplied_geometry, uncertainty_px=1.)
                fusion = frozen_fuse if method == 'frozen_soft_v2' else fuse_confidence
                pending_kwargs = ({'return_pending': True, 'previous_pending': pending}
                                  if method == 'new_soft' else {})
                fused = fusion(
                    evidence, previous_confidence=history, previous_mask=old_visible, previous_weak_age=weak_age,
                    motion_h=sample.motion_h if method != 'new_soft_spatial' else None,
                    dt_ms=1000 / 30., **pending_kwargs)
                score, visible, details, weak_age = fused[:4]
                if method == 'new_soft':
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
            if i:
                warped = cv2.warpPerspective(masks[-1], sample.motion_h, (512, 384),
                                             flags=cv2.INTER_NEAREST)
                union_pixels = np.count_nonzero((warped != 0) | (visible != 0))
                row['aligned_xor_over_union'] = np.count_nonzero((warped != 0) ^ (visible != 0)) / max(1, union_pixels)
            rows.append(row)
            masks.append(visible)
            scores.append(score)
        times = [r['pixel_stage_ms'] for r in rows]
        summaries[method] = dict(iou_mean=float(np.mean([r['iou'] for r in rows])),
                                 recall_mean=float(np.mean([r['recall'] for r in rows])),
                                 precision_mean=float(np.mean([r['precision'] for r in rows])),
                                 aligned_xor_over_union_mean=float(np.mean([r['aligned_xor_over_union'] for r in rows[1:]])),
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
    writer = cv2.VideoWriter(str(out / 'comparison.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 30., (512 * (1 + len(predictions)), 420))
    if not writer.isOpened():
        raise RuntimeError('Could not open MP4 writer')
    try:
        for i, sample in enumerate(sequence):
            panels = []
            for name in ('input', *predictions):
                im = sample.image.copy()
                if name != 'input':
                    mask = predictions[name][i] != 0
                    im[mask] = (.5 * im[mask] + np.array([30, 245, 40]) * .5).astype(np.uint8)
                panel = np.full((420, 512, 3), 245, np.uint8)
                panel[36:] = im
                cv2.putText(panel, name, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (30, 30, 30), 1, cv2.LINE_AA)
                panels.append(panel)
            frame = np.concatenate(panels, axis=1)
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
    report = dict(description='Controlled injected measurement jitter, not real-football or end-to-end timing.',
                  shape=[384, 512], frames=args.frames, fps=30, seed=20261024,
                  perturbation=dict(center_amplitude_px=1.6, angle_amplitude_deg=.22, width_amplitude_px=2.3),
                  truth_raster_aligned_xor_over_union_mean=float(np.mean(truth_jitter)),
                  known_motion_for_fusion=True, no_oracle_occlusion=True, methods=summaries,
                  frozen_baseline=frozen, frozen_soft_v2_baseline=frozen_soft,
                  source_sha256=initial_hashes)
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
