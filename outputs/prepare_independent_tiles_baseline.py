"""Prepare a separate baseline run tree with an explicitly audited harness overlay."""
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_realtime import file_hash, verify_snapshot


def main():
    original = ROOT / 'outputs/independent_tiles_baseline_015aa60'
    manifest_path = ROOT / 'outputs/independent_tiles_baseline_manifest.json'
    target = ROOT / 'outputs/independent_tiles_baseline_execution'
    manifest = verify_snapshot(original, manifest_path)
    native_manifest = json.loads((original / 'white_line/_native_bin/manifest.json').read_text())
    if (native_manifest['source_sha256'] != file_hash(original / 'white_line/_native_lsd.c')
            or native_manifest['binary_sha256'] != file_hash(original / 'white_line/_native_bin/lsd_native.dll')):
        raise ValueError('Baseline native build does not match its recorded source and binary')
    if target.exists():
        raise FileExistsError('Refusing to overwrite a baseline execution tree')
    target.mkdir()
    for name, item in manifest['files'].items():
        destination = (target / name).resolve()
        if not destination.is_relative_to(target.resolve()):
            raise ValueError('Baseline path escaped execution tree')
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / name, destination)
        if file_hash(destination) != item['sha256']:
            raise ValueError('Baseline copy differs: ' + name)
    overlay = {}
    for name in ('scripts/benchmark_independent_latency.py',
                 'scripts/benchmark_realtime.py',
                 'scripts/benchmark_synchronous_ordering.py'):
        source = ROOT / name
        overlay[name] = dict(original_sha256=manifest['files'][name]['sha256'],
            harness_sha256=file_hash(source))
        shutil.copyfile(source, target / name)
    native_files = {}
    for name in ('lsd_native.dll', 'manifest.json'):
        source = original / 'white_line/_native_bin' / name
        destination = target / 'white_line/_native_bin' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        native_files[name] = file_hash(destination)
    unchanged = [name for name in manifest['files'] if name not in overlay]
    if not all(file_hash(target / name) == manifest['files'][name]['sha256']
               for name in unchanged):
        raise ValueError('An algorithm/source file changed in the baseline run tree')
    verify_snapshot(original, manifest_path)
    record = dict(schema='independent-tiles-baseline-overlay-v1',
        baseline_commit=manifest['repository_commit'],
        original_manifest_sha256=file_hash(manifest_path),
        immutable_snapshot_verified=True, unchanged_tracked_files=len(unchanged),
        overlay=overlay, native_files=native_files,
        all_white_line_sources_equal_original=True,
        note='Only listed evaluation harness files differ; original snapshot remains untouched.')
    output = ROOT / 'outputs/independent_tiles_baseline_overlay.json'
    if output.exists():
        raise FileExistsError('Refusing to overwrite the baseline overlay ledger')
    output.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
