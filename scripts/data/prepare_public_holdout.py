"""Fetch the preselected TS-WorldCup holdout with bounded HTTP Range reads.

The plan is fixed before downloading or running segmentation. Visibility is
reported from published calibration and never used to replace selected clips.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile
import zlib

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.data.prepare_calibrated_samples import (
    RangeReader, TS_URL, base_manifest, frame_record)
from experiments.data.calibrated_data import TS_WORLDCUP_TEMPLATE_YARDS, load_calibrated_manifest
from experiments.scenes.full_line_scenes import _parents_from_template
from white_line.projected_regions import project_regions, REGION_IDS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(plan_path, output_path, cache):
    plan_path, output_path, cache = map(lambda p: Path(p).resolve(), (plan_path, output_path, cache))
    if output_path.exists():
        raise ValueError('Holdout manifest exists; refusing to overwrite frozen selection/results')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan.get('schema_version') != 'public-holdout-selection-v1' or plan['source_url'] != TS_URL:
        raise ValueError('Unexpected holdout selection/source')
    if not 0 < plan['maximum_incremental_network_bytes'] <= 80 * 1024 * 1024:
        raise ValueError('Incremental transfer cap must not exceed 80 MiB')
    if plan['source_frame_ids'] != list(range(1, 31)):
        raise ValueError('This fixed holdout requires original frames 1 through 30')
    sequences = plan['sequences']
    if len(sequences) != 4 or len(set(sequences)) != 4:
        raise ValueError('Four fixed distinct sequences are required')
    for sequence in sequences:
        parts = sequence.split('/')
        if (len(parts) != 2 or parts[0] not in ('left', 'right')
                or not parts[1] or '..' in parts[1] or '\\' in parts[1]):
            raise ValueError('Invalid selected sequence identifier')
    cache_root = (ROOT / 'outputs/datasets').resolve()
    if not cache.is_relative_to(cache_root):
        raise ValueError('Broadcast cache must remain within ignored outputs/datasets')
    old_path = (plan_path.parent / plan['previous_manifest_path']).resolve()
    if sha256(old_path) != plan['previous_manifest_sha256']:
        raise ValueError('Previous-use inventory changed after holdout selection')
    previous = json.loads(old_path.read_text(encoding='utf-8'))
    used_members = {row['archive_image_member'] for row in previous['frames']}
    used_hashes = {row['image_sha256'] for row in previous['frames']}
    manifest = base_manifest('TS-WorldCup-public-holdout-v1', TS_WORLDCUP_TEMPLATE_YARDS, TS_URL)
    manifest.update(world_coordinates='centred normalized pitch chart, numerically 105 x 68; not surveyed metres',
        coordinate_units='normalized_pitch_chart', sequence_type='real_contiguous_frames',
        fps=25., replay_fps=25.,
        timing_source='25 fps is a replay assumption; original acquisition timestamps/fps were not supplied by the archive',
        selection_plan_path=Path(os.path.relpath(plan_path, output_path.parent)).as_posix(),
        selection_plan_sha256=sha256(plan_path), selection_rule=plan['selection_rule'],
        references=plan['official_source_urls'], source_checked_utc=plan['official_sources_checked_utc'],
        warmup_frames_per_scene=10, live_frames_per_scene=20,
        surveyed_metric_calibration_available=False, independent_physical_width_gt_available=False,
        pixel_ground_truth_available=False, source_scene_identity='dataset sequence IDs; match identity is not inferred from filenames',
        center_category_available=False,
        parent_segments_world=_parents_from_template(TS_WORLDCUP_TEMPLATE_YARDS).tolist(),
        selection_unchanged_after_visibility_review=True)
    reader = RangeReader(TS_URL, maximum_bytes=plan['maximum_incremental_network_bytes'])
    if reader.size != plan['expected_archive_bytes'] or reader.etag != plan['expected_archive_etag']:
        raise ValueError('Source archive version differs from the index used for preselection')
    counters, crc_records = {}, []
    with zipfile.ZipFile(reader) as archive:
        for sequence in sequences:
            counts = {key: dict(child_visible_frames=0, parent_visible_frames=0) for key in REGION_IDS}
            for number in plan['source_frame_ids']:
                image_member = f'TS-WorldCup/Dataset/80_95/{sequence}/IMG_{number:03d}.jpg'
                h_member = f'TS-WorldCup/Annotations/80_95/{sequence}/IMG_{number:03d}_homography.npy'
                if image_member in used_members:
                    raise ValueError('Selected image was used in the earlier dataset')
                image_path = cache / sequence / f'IMG_{number:03d}.jpg'
                h_path = cache / sequence / f'IMG_{number:03d}_homography.npy'
                for member, destination in ((image_member, image_path), (h_member, h_path)):
                    info = archive.getinfo(member)
                    if info.is_dir() or not 0 < info.file_size <= 5 * 1024 * 1024:
                        raise ValueError('Unexpected selected archive member')
                    if destination.exists():
                        raw = destination.read_bytes()
                        if len(raw) != info.file_size or zlib.crc32(raw) & 0xffffffff != info.CRC:
                            raise ValueError('Existing cache fails upstream size/CRC; refusing overwrite')
                    else:
                        raw = archive.read(member)  # zipfile checks upstream CRC.
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(raw)
                    crc_records.append(dict(member=member, crc32=f'{info.CRC:08x}', bytes=info.file_size,
                        sha256=hashlib.sha256(raw).hexdigest()))
                row = frame_record(image_path, h_path, output_path, TS_WORLDCUP_TEMPLATE_YARDS,
                    'holdout_' + sequence.replace('/', '_'), number, (number-1)*40., TS_URL,
                    image_member, h_member)
                if row['image_sha256'] in used_hashes:
                    raise ValueError('Selected image pixels duplicate a previously used source file')
                row['phase'] = 'warmup' if number <= 10 else 'live'
                row['source_sequence_id'] = sequence
                manifest['frames'].append(row)
                shape = (row['image_size'][1], row['image_size'][0], 3)
                children = project_regions(shape, row['world_to_image'], segments=manifest['segments_world'])
                parents = project_regions(shape, row['world_to_image'], segments=manifest['parent_segments_world'])
                for child, parent in zip(children, parents):
                    counts[child.region_id]['child_visible_frames'] += child.bbox is not None
                    counts[parent.region_id]['parent_visible_frames'] += parent.bbox is not None
            counters[sequence] = counts
            print(f'Prepared {sequence}: 30 frames; cumulative network {reader.downloaded} bytes', flush=True)
    manifest.update(download=dict(transport='bounded HTTP Range; no whole archive download',
        incremental_network_bytes=reader.downloaded, network_cap_bytes=plan['maximum_incremental_network_bytes'],
        archive_bytes=reader.size, archive_etag=reader.etag, full_archive_sha256=None,
        integrity='Selected member ZIP CRC plus per-file SHA256; whole archive was not downloaded or hashed'),
        selected_members=crc_records, calibration_visibility=counters,
        visibility_definition='Geometric image intersection under published H and nominal .12 chart width; not observed white paint, segmentation accuracy or surveyed physical width',
        previous_use_check=dict(previous_manifest_sha256=sha256(old_path),
            prior_source_image_count=len(used_members), overlapping_source_members=0, overlapping_file_sha256=0),
        prepared_utc=datetime.now(timezone.utc).isoformat())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    load_calibrated_manifest(output_path, verify_images=True)
    for sequence in sequences:
        selected = [dict(row) for row in manifest['frames'] if row['source_sequence_id'] == sequence
                    and (row['frame_id'] <= 11 or row['frame_id'] == 30)]
        for row in selected:
            row['split'] = 'warmup' if row['frame_id'] <= 10 else 'heldout'
        side, identifier = sequence.split('/')
        year = identifier[:4]
        audit_path = output_path.parent / f'width_{year}_{side}.json'
        if audit_path.exists():
            raise ValueError('Width audit selection already exists; refusing overwrite')
        audit = {**manifest, 'schema_version': 'width-warmup-audit-v1',
            'match_id': 'holdout_' + sequence.replace('/', '_'), 'target_id': side + '_penalty_front',
            'source_manifest_sha256': sha256(output_path), 'frames': selected,
            'selection': 'Unchanged prespecified clip: IMG001-010 warmup, IMG011 and IMG030 held out; no threshold tuning or source replacement.'}
        audit_path.write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(manifest=str(output_path), frames=len(manifest['frames']),
        incremental_network_bytes=reader.downloaded, calibration_visibility=counters), indent=2), flush=True)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'data/public_holdout_v1/selection_plan.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/public_holdout_v1/ts_worldcup_holdout.json')
    parser.add_argument('--cache', type=Path, default=ROOT / 'outputs/datasets/ts_public_holdout_v1')
    args = parser.parse_args(argv)
    prepare(args.plan, args.output, args.cache)


if __name__ == '__main__':
    main()
