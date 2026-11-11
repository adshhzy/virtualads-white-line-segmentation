"""Additional seeded pixel-stage checks, independent of the sequence generator.

Ground truth describes analytic paint before sensor noise. Report false positives
as well as recall; neither known geometry nor static synthesis validates a live
football feed. Thresholds are not fitted by this script.
"""

from pathlib import Path as _ScriptPath
import sys as _script_sys

_SCRIPT_ROOT = _ScriptPath(__file__).resolve().parents[2]
if str(_SCRIPT_ROOT) not in _script_sys.path:
    _script_sys.path.insert(0, str(_SCRIPT_ROOT))

from pathlib import Path
import argparse
import json
from time import perf_counter_ns

import cv2
import numpy as np

from white_line.observations import LineGeometry
from white_line.baselines.stage12.local_evidence import LocalLineObserver
from white_line.soft_visibility import SoftVisibilityEstimator
from white_line.baselines.soft_v2.soft_visibility import SoftVisibilityEstimator as OldEstimator
from white_line.baselines.soft_v2.observations import LineGeometry as OldGeometry
from white_line.baselines.weak_v3.soft_visibility import SoftVisibilityEstimator as WeakV3Estimator
from white_line.baselines.weak_v3.observations import LineGeometry as WeakV3Geometry
from experiments.evaluation.evaluate_visibility import (FROZEN_ROOT, FROZEN_SOFT_ROOT, FROZEN_WEAK_ROOT,
    _verify_frozen_snapshot, _visibility_source_hashes, _statistics)


def scene(seed, contrast, noise, orientation, absent=False):
    rng = np.random.default_rng(seed)
    h, w = 192, 256
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    if orientation == 'vertical':
        p0, p1 = np.array([109., 0.]), np.array([135., h - 1.])
    else:
        p0, p1 = np.array([0., 40.]), np.array([w - 1., 141.])
    true = LineGeometry(p0, p1, 9., 13.)
    dx, dy = xx - p0[0], yy - p0[1]
    along = dx * true.direction[0] + dy * true.direction[1]
    distance = dx * true.normal[0] + dy * true.normal[1]
    half_width = (9. + (13. - 9.) * along / true.length) / 2
    band = (np.abs(distance) <= half_width) & (along >= 0) & (along <= true.length)
    # Grass has slow spatial tone variation plus independent small-scale noise.
    gray = (80. + 4 * np.sin(xx / 19.) + 3 * np.cos(yy / 27.)
            + rng.normal(0, noise, (h, w)))
    truth = band.copy()
    hole = band & (along > .43 * true.length) & (along < .54 * true.length)
    truth[hole] = False
    if absent:
        truth[:] = False
    gray[truth] += contrast
    # Bright small foreign object intersects the search neighbourhood.
    speck = ((along - .74 * true.length) ** 2 + (distance - 9.) ** 2 < 2.2 ** 2)
    gray[speck] += 40
    truth[speck] = False
    # Explicit occlusion is supplied equally to all methods.
    occlusion = (along > .24 * true.length) & (along < .29 * true.length) & (np.abs(distance) < 20)
    gray[occlusion] = 180
    truth[occlusion] = False
    image = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    # Deliberately imperfect geometry; every method sees the identical estimate.
    measured = LineGeometry(p0 + 1.3 * true.normal, p1 + 1.3 * true.normal, 7., 10.)
    return image, truth, hole & ~occlusion, speck & ~occlusion, occlusion.astype(np.uint8), measured


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new or empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    snapshots = {name: _verify_frozen_snapshot(root) for name, root in (
        ('frozen_stage12', FROZEN_ROOT), ('frozen_soft_v2', FROZEN_SOFT_ROOT), ('frozen_weak_v3', FROZEN_WEAK_ROOT))}
    source_hashes = _visibility_source_hashes()
    cv2.setNumThreads(1)
    methods = {'frozen_stage12': LocalLineObserver(), 'frozen_soft_v2': OldEstimator(),
               'frozen_weak_v3': WeakV3Estimator(), 'new_soft_spatial': SoftVisibilityEstimator(),
               'new_robust_spatial': SoftVisibilityEstimator(background_mode='robust_weak')}
    rows = []
    for seed in (918173, 918181):
        for orientation in ('vertical', 'diagonal'):
            for noise in (2., 6.):
                for contrast in (0., 6., 9., 15., 25.):
                    image, truth, hole, speck, occ, geom = scene(seed, contrast, noise, orientation, absent=contrast == 0)
                    for name, method in methods.items():
                        started = perf_counter_ns()
                        if name == 'frozen_stage12':
                            mask = method.visible_mask(image, geom, occ) != 0
                        else:
                            geometry_class = (OldGeometry if name == 'frozen_soft_v2' else
                                              WeakV3Geometry if name == 'frozen_weak_v3' else LineGeometry)
                            line = geometry_class(geom.p0, geom.p1, geom.width0, geom.width1)
                            mask = method.compute(image, line, occ).confidence >= .58
                        elapsed_ms = (perf_counter_ns() - started) / 1e6
                        tp = int(np.count_nonzero(mask & truth))
                        fp = int(np.count_nonzero(mask & ~truth))
                        fn = int(np.count_nonzero(~mask & truth))
                        rows.append(dict(seed=seed, orientation=orientation, noise=noise, contrast=contrast,
                                         method=name, pixel_stage_ms=elapsed_ms, tp=tp, fp=fp, fn=fn, truth_pixels=int(truth.sum()),
                                         hole_fp=int(np.count_nonzero(mask & hole)), hole_pixels=int(hole.sum()),
                                         distractor_fp=int(np.count_nonzero(mask & speck)),
                                         occlusion_fp=int(np.count_nonzero(mask & (occ != 0)))))
    summaries = {}
    for name in methods:
        summaries[name] = {}
        for contrast in (0., 6., 9., 15., 25.):
            selected = [r for r in rows if r['method'] == name and r['contrast'] == contrast]
            sums = {key: sum(r[key] for r in selected) for key in ('tp', 'fp', 'fn', 'truth_pixels', 'hole_fp', 'hole_pixels', 'distractor_fp', 'occlusion_fp')}
            summaries[name][str(contrast)] = dict(**sums, recall=sums['tp'] / sums['truth_pixels'] if sums['truth_pixels'] else None,
                precision=sums['tp'] / (sums['tp'] + sums['fp']) if sums['tp'] + sums['fp'] else None,
                hole_false_fraction=sums['hole_fp'] / sums['hole_pixels'],
                pixel_stage_ms=_statistics([r['pixel_stage_ms'] for r in selected]))
    if source_hashes != _visibility_source_hashes():
        raise RuntimeError('Source changed during evaluation; rerun in a new directory')
    for root in (FROZEN_ROOT, FROZEN_SOFT_ROOT, FROZEN_WEAK_ROOT):
        _verify_frozen_snapshot(root)
    report = dict(description=__doc__, trials=len(rows) // len(methods), methods=summaries, rows=rows,
                  frozen_baselines=snapshots,
                  timing='Pixel estimator only, single OpenCV thread; no temporal tracking in this independent-frame holdout.',
                  source_sha256=source_hashes)
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(summaries))


if __name__ == '__main__':
    main()
