"""Optional batching of rectified tiles for CUDA STD-LSD detection."""
from time import perf_counter

from .block_lsd import _normalize_lsd_tile, _tile_maps, merge_full_line, prepare_full_line, run_tile_group
from .observation_preprocessing import sample_observation_tile


def _sample_cuda_tiles(plan, shared, tile_ids):
    """Own one group's exact inputs; normalization is shared with CPU detection."""
    started = perf_counter()
    batch = dict(tiles={}, inputs=[], ids=[], sampling_ms=0., batch_calls=0)
    for tile_id in tile_ids:
        mark = perf_counter()
        mx, my = _tile_maps(plan.prior.p0, plan.prior_direction,
            plan.normal_components, plan.along_values[tile_id])
        tile, valid = sample_observation_tile(shared, mx, my)
        batch['sampling_ms'] += (perf_counter() - mark) * 1000.
        enhanced, dynamic, reason = _normalize_lsd_tile(tile, valid, plan.options['min_edge_contrast'])
        batch['tiles'][tile_id] = [tile, valid, None, 0., dynamic, reason]
        if enhanced is not None:
            batch['inputs'].append(enhanced)
            batch['ids'].append(tile_id)
    batch['preparation_ms'] = (perf_counter() - started) * 1000.
    return batch


def _detect_cuda_tiles(detector, batches):
    """Resolve an ordered batch, assigning its wall interval once across tiles."""
    inputs = [image for batch in batches for image in batch['inputs']]
    if not inputs:
        return
    mark = perf_counter()
    detections = detector.detect_many(inputs)
    elapsed = (perf_counter() - mark) * 1000.
    if not isinstance(detections, (tuple, list)) or len(detections) != len(inputs):
        raise ValueError('CUDA detector must return one ordered result per tile')
    position = 0
    for batch in batches:
        batch['batch_calls'] = int(position == 0 and bool(batch['ids']))
        for tile_id in batch['ids']:
            batch['tiles'][tile_id][2] = detections[position]
            batch['tiles'][tile_id][3] = elapsed / len(inputs)
            position += 1


def observe_full_lines_cuda(frame_bgr, priors, *, prepared=None, **options):
    """Batch one frame's optimized detector inputs, preserving independent fits.

    None priors and early-return plans retain their original slots. Native
    evidence and detect-only adapters retain the existing serial execution.
    Shared detection elapsed is apportioned per candidate tile; no fit or
    confidence evidence from one physical parent enters another parent's fit.
    """
    if options.get('lsd_backend') != 'cuda_optimized':
        raise ValueError('Frame-level CUDA batching requires cuda_optimized')
    plans = [None if prior is None else prepare_full_line(frame_bgr, prior,
        prepared=prepared, **options) for prior in priors]
    active = [index for index, item in enumerate(plans)
              if item is not None and item[0].early_reason is None]
    detector, batches = None, {}
    if active:
        from ._cuda_lsd import get_detector
        detector = get_detector(optimized=True)
        if (all(plans[index][0].diagnostics['evidence_backend'] == 'python' for index in active)
                and callable(getattr(detector, 'detect_many', None))):
            batches = {index: _sample_cuda_tiles(plan, shared, range(len(plan.starts)))
                for index in active for plan, shared in [plans[index]]}
            _detect_cuda_tiles(detector, list(batches.values()))
    results = []
    for index, item in enumerate(plans):
        if item is None:
            results.append(None)
            continue
        plan, shared = item
        groups = [] if plan.early_reason is not None else [run_tile_group(plan, shared,
            range(len(plan.starts)), detector=detector, _cuda_batch=batches.get(index))]
        results.append(merge_full_line(plan, groups))
    return results
