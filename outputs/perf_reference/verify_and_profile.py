"""Compare a frozen pre-optimization estimator with the current implementation."""
from pathlib import Path
import cProfile
import importlib.util
import io
import json
import pstats
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from white_line.observations import LineGeometry
from white_line.soft_visibility import SoftVisibilityEstimator
from white_line.evaluate_synthetic import CASES, generate_sequence

cv2.setNumThreads(1)
spec = importlib.util.spec_from_file_location('white_line._spatial_perf_reference',
                                             Path(__file__).with_name('soft_visibility_candidate2.py'))
reference = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)
old, new = reference.SoftVisibilityEstimator(), SoftVisibilityEstimator()
rows = [json.loads(line) for line in (ROOT / 'outputs/visibility_final_v2/runs/static/auto/new_soft/frames.jsonl').read_text().splitlines()]
scenes = []
for row, path in zip(rows, sorted((ROOT / 'data/samples/jpeg').glob('*'))):
    geometry = None if row['geometry'] is None else LineGeometry(**row['geometry'])
    uncertainty = max(0., (row['visibility_diagnostics'].get('search_margin_px', 6.) - 6.) / 2.)
    scenes.append((path.name, cv2.imread(str(path)), geometry, None, uncertainty))
for case in CASES:
    for frame in generate_sequence(case, frames=12):
        for mask in (None, frame.occlusion_mask):
            scenes.append((f'{case}_{frame.frame_id}_masked{mask is not None}', frame.image,
                           frame.geometry, mask, 2.))
rng = np.random.default_rng(20261025)
for index in range(16):
    shape = (200, 260)
    image = rng.integers(35, 180, (*shape, 3), dtype=np.uint8)
    geometry = LineGeometry([20 + 12 * index, 0], [70 + 8 * index, 199], 4., 14.)
    mask = np.zeros(shape, np.uint8)
    mask[70:95, :] = 1
    scenes.append((f'random_{index}', image, geometry, mask, float(index % 4)))
checks = []
for name, image, geometry, mask, uncertainty in scenes:
    a = old.compute(image, geometry, mask, uncertainty)
    b = new.compute(image, geometry, mask, uncertainty)
    for field in ('search_mask', 'eligible', 'structural_support', 'confidence'):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=f'{name}: {field}')
    np.testing.assert_array_equal(a.confidence >= .58, b.confidence >= .58)
    checks.append({'name': name, 'all_four_arrays_bit_exact': True,
                   'search_pixels': b.diagnostics['search_pixels'],
                   'structure_sampled_pixels': b.diagnostics.get('structure_sampled_pixels', 0)})
_, image, geometry, mask, uncertainty = scenes[3]
timings = {}
for name, estimator in (('before', old), ('after', new)):
    for _ in range(5):
        estimator.compute(image, geometry, mask, uncertainty)
    samples = []
    for _ in range(40):
        start = perf_counter()
        estimator.compute(image, geometry, mask, uncertainty)
        samples.append((perf_counter() - start) * 1000.)
    timings[name] = {'mean_ms': float(np.mean(samples)), 'p50_ms': float(np.median(samples)),
                     'p95_ms': float(np.percentile(samples, 95))}
profile = cProfile.Profile()
profile.enable()
for _ in range(40):
    new.compute(image, geometry, mask, uncertainty)
profile.disable()
stream = io.StringIO()
pstats.Stats(profile, stream=stream).sort_stats('cumtime').print_stats(16)
Path(__file__).with_name('profile_after.txt').write_text(stream.getvalue())
report = {'verified_scenes': len(checks), 'checks': checks, '7AD_pixel_estimator_microbenchmark': timings,
          'scope': 'short single-thread CPU estimator microbenchmark, not total tracker or broadcast latency'}
Path(__file__).with_name('equivalence_and_microbenchmark.json').write_text(json.dumps(report, indent=2))
print(json.dumps({'verified_scenes': len(checks), 'all_four_arrays_bit_exact': True,
                  '7AD_pixel_estimator_microbenchmark': timings}, indent=2))
print(stream.getvalue())
