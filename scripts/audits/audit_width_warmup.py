"""Audit warmup rejection gates and an untouched held-out view of one line.

This is an optical consistency check on independent images, not a survey of
paint width. The manifest declares units and the limits of its calibration.
Original broadcast media remain in the ignored dataset cache.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from white_line.block_lsd import observe_full_line
from white_line.observations import LineGeometry
from white_line.projected_regions import REGION_IDS, project_regions, _homography
from white_line.width_calibration import MatchWidthCalibrator, project_width_samples


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('schema_version') != 'width-warmup-audit-v1':
        raise ValueError('Expected a width-warmup-audit-v1 manifest')
    if data.get('target_id') not in REGION_IDS or not isinstance(data.get('coordinate_units'), str):
        raise ValueError('Explicit target and coordinate units are required')
    parents = np.asarray(data['parent_segments_world'], np.float64)
    if parents.shape not in ((3, 2, 2), (3, 2, 3)) or not np.isfinite(parents).all():
        raise ValueError('Three finite parent segments are required')
    if parents.shape[-1] == 3:
        if np.any(parents[..., 2] != 0):
            raise ValueError('Parent segments must lie on z=0')
        parents = parents[..., :2]
    if np.any(np.linalg.norm(parents[:, 1] - parents[:, 0], axis=1) <= 1e-6):
        raise ValueError('Parent segments must have positive length')
    seen_frames, seen_hashes, splits = set(), set(), Counter()
    for row in data['frames']:
        identity = (row['scene_id'], row['frame_id'])
        if identity in seen_frames or row['image_sha256'] in seen_hashes:
            raise ValueError('Repeated source frames cannot count as independent warmup/held-out images')
        if row['split'] not in ('warmup', 'heldout'):
            raise ValueError('Every source frame must have a fixed warmup/heldout split')
        seen_frames.add(identity)
        seen_hashes.add(row['image_sha256'])
        splits[row['split']] += 1
        _homography(row['world_to_image'], 'world_to_image')
    if not splits['warmup'] or not splits['heldout']:
        raise ValueError('Both warmup and held-out images are required')
    return data, parents


def prepare_cache(manifest_path):
    """Restore only named WC14 members, verifying archive and individual SHA."""
    from scripts.data.prepare_calibrated_samples import ensure_wc_archive
    manifest_path = Path(manifest_path).resolve()
    data, _ = load_manifest(manifest_path)
    if data.get('dataset') != 'WorldCup2014-ESP-CHI-width-diagnostic':
        raise ValueError('Automatic cache preparation supports only the recorded WC14 source')
    archive = ROOT / 'outputs/datasets/soccer_data.tar.gz'
    archive.parent.mkdir(parents=True, exist_ok=True)
    ensure_wc_archive(archive)
    if _sha(archive) != data['archive_sha256']:
        raise ValueError('Archive SHA mismatch')
    cache_root = (ROOT / 'outputs/datasets').resolve()
    with tarfile.open(archive) as source:
        for row in data['frames']:
            for path_key, member_key, hash_key in (
                ('image_path', 'archive_image_member', 'image_sha256'),
                ('original_homography_path', 'archive_homography_member', 'original_homography_sha256')):
                destination = (manifest_path.parent / row[path_key]).resolve()
                if not destination.is_relative_to(cache_root):
                    raise ValueError('Cache destination must remain within outputs/datasets')
                if destination.exists():
                    if _sha(destination) != row[hash_key]:
                        raise ValueError('Existing cache SHA mismatch; refusing to overwrite it')
                    continue
                member = source.getmember(row[member_key])
                if not member.isfile() or member.size > 5 * 1024 * 1024:
                    raise ValueError('Unexpected archive member')
                raw = source.extractfile(member).read()
                if hashlib.sha256(raw).hexdigest() != row[hash_key]:
                    raise ValueError('Source member SHA mismatch')
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(raw)


def audit_manifest(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest, parents = load_manifest(manifest_path)
    target = manifest['target_id']
    index = REGION_IDS.index(target)
    direction = parents[index, 1] - parents[index, 0]
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    calibrator = MatchWidthCalibrator(manifest['match_id'],
        coordinate_units=manifest['coordinate_units'])
    profile, freeze_error, records = None, None, []
    # The estimator never sees held-out samples before the warmup profile is
    # frozen. The manifest split and input bytes are recorded in the report.
    rows = sorted(manifest['frames'], key=lambda row: row['split'] != 'warmup')
    for row in rows:
        image_path = (manifest_path.parent / row['image_path']).resolve()
        if _sha(image_path) != row['image_sha256']:
            raise ValueError('Image SHA mismatch: ' + row['image_path'])
        source_h = row.get('original_homography_path')
        if source_h is not None and _sha(manifest_path.parent / source_h) != row['original_homography_sha256']:
            raise ValueError('Original calibration SHA mismatch')
        image = cv2.imread(str(image_path))
        if image is None or list(image.shape[1::-1]) != row['image_size']:
            raise ValueError('Image decode/shape mismatch')
        if row['split'] == 'heldout' and profile is None and freeze_error is None:
            try:
                # Other identities were not studied. Their explicit fallback
                # records are never presented as calibrated target estimates.
                profile = calibrator.freeze({key: .12 for key in REGION_IDS if key != target})
            except ValueError as exc:
                freeze_error = str(exc)
        matrix = _homography(row['world_to_image'], 'world_to_image')
        region = project_regions(image.shape, matrix, segments=parents,
                                 physical_line_width=.12)[index]
        record = dict(source_frame_id=row['source_frame_id'], scene_id=row['scene_id'],
            frame_id=row['frame_id'], split=row['split'], image_sha256=row['image_sha256'],
            projection_status=region.status, projected_widths_px=None if region.widths is None else region.widths.tolist(),
            accepted=False, reason='projection_' + region.status, observation=None,
            pixel_projection_gate=None, world_sample_counts=None, frame_gate=None,
            pre_bounds_world_width_statistics=None, optical_consistency=None)
        if region.bbox is not None:
            geometry = LineGeometry(*region.endpoints, *region.widths)
            observed = observe_full_line(image, geometry)
            values, weights, gate = project_width_samples(observed.width_samples,
                np.linalg.inv(matrix), normal, fallback_normal=geometry.normal)
            record.update(observation=observed.diagnostics, pixel_projection_gate=gate)
            if values:
                record['pre_bounds_world_width_statistics'] = dict(count=len(values),
                    min=float(np.min(values)), median=float(np.median(values)), max=float(np.max(values)))
            if row['split'] == 'warmup':
                outcome = calibrator.add_frame(target, (row['scene_id'], row['frame_id']), values, weights)
            else:
                heldout_calibrator = MatchWidthCalibrator('heldout-only', coordinate_units=manifest['coordinate_units'])
                outcome = heldout_calibrator.add_frame(target, row['frame_id'], values, weights)
            record.update(outcome)
            record['reason'] = outcome.get('reason', 'accepted')
            if row['split'] == 'heldout' and profile is not None and outcome['accepted']:
                frozen_width = profile['widths_world'][target]
                observed_width = outcome['width_world']
                record['optical_consistency'] = dict(
                    frozen_width_world=frozen_width, heldout_width_world=observed_width,
                    relative_disagreement=abs(observed_width - frozen_width) / frozen_width,
                    absolute_disagreement_world=abs(observed_width - frozen_width),
                    independent_physical_width_error=None,
                    interpretation='held-out optical repeatability with the same edge observer; not independent paint-width ground truth')
        records.append(record)
    counts = {}
    for split in ('warmup', 'heldout'):
        subset = [row for row in records if row['split'] == split]
        pixel_rejects, world_rejects = Counter(), Counter()
        world_count = 0
        for row in subset:
            pixel_rejects.update((row['pixel_projection_gate'] or {}).get('reject_counts', {}))
            world_rejects.update((row['world_sample_counts'] or {}).get('reject_counts', {}))
            world_count += (row['world_sample_counts'] or {}).get('input_count', 0)
        counts[split] = dict(frames=len(subset), accepted_frames=sum(row['accepted'] for row in subset),
            frame_reasons=dict(Counter(row['reason'] for row in subset)),
            observation_reasons=dict(Counter((row['observation'] or {}).get('reason', 'not_observed') for row in subset)),
            pixel_projection_reject_counts=dict(pixel_rejects), world_reject_counts=dict(world_rejects),
            pre_bounds_world_samples=world_count,
            bounds_censored_fraction=((world_rejects['below_bounds'] + world_rejects['above_bounds'])
                / world_count if world_count else None))
    physical_ready = bool(manifest.get('surveyed_metric_calibration_available')
                          and manifest.get('independent_physical_width_gt_available')
                          and manifest['coordinate_units'] == 'metres')
    return dict(schema_version='width-warmup-audit-result-v1', manifest_sha256=_sha(manifest_path),
        dataset=manifest['dataset'], match_id=manifest['match_id'], target_id=target,
        coordinate_units=manifest['coordinate_units'], source_manifest=manifest,
        physical_width_accuracy_verifiable=physical_ready,
        physical_validation_status='independent_truth_not_evaluated_by_this_optical_audit' if physical_ready else
            'blocked_missing_surveyed_metric_calibration_or_independent_physical_width_truth',
        selected_target_estimated=profile is not None, profile=profile, freeze_error=freeze_error,
        thresholds=dict(min_width_px=2.5, min_quality=.35, min_independent_frames=3,
                        width_bounds_world=[.04, .18], max_relative_mad=.18,
                        min_valid_sample_fraction=.5),
        counts=counts, frames=records,
        censoring_note='Accepted medians use only in-bounds survivors. Similar held-out medians can result from bound truncation; inspect pre-bounds distributions and rejected fractions before interpreting agreement.',
        source_sha256={path.relative_to(ROOT).as_posix(): _sha(path) for path in (
            ROOT / 'scripts/audits/audit_width_warmup.py',
            *[next(path for path in (ROOT / 'core/white_line' / name, ROOT / 'white_line' / name)
                   if path.is_file()) for name in ('width_calibration.py', 'block_lsd.py')])},
        scope='single target; held-out views never update warmup profile; bootstrap .12 is not a measured result')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path,
        default=ROOT / 'data/width_warmup_demo/wc14_esp_chi_right.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/width_warmup_audit/report.json')
    parser.add_argument('--prepare-cache', action='store_true')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError('Output already exists; choose a new audit path')
    if args.prepare_cache:
        prepare_cache(args.manifest)
    cv2.setNumThreads(1)
    result = audit_manifest(args.manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('selected_target_estimated',
        'physical_width_accuracy_verifiable', 'physical_validation_status', 'counts')}, indent=2))


if __name__ == '__main__':
    main()
