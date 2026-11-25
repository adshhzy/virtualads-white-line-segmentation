"""Paired synchronous replay of an archived and a current torch_parallel revision."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter, process_time
from types import ModuleType, SimpleNamespace

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks import benchmark_cuda_lsd as geometry
from scripts.benchmarks import benchmark_cuda_lsd_optimized as replay
from scripts.benchmarks.benchmark_realtime import canonical, execution_sources, file_hash, jsonable


METHODS = ("baseline", "current")
PUBLIC_MODULE = "white_line._torch_parallel"
SOURCE_FILES = ("_torch_parallel.py", "_torch_parallel_fit.py", "_torch_parallel_profiles.py")


def load_baseline(directory, archive):
    directory = directory.resolve()
    hashes = {name: file_hash(directory / name) for name in SOURCE_FILES}
    for name, digest in hashes.items():
        if digest != archive.report["source_sha256"]["core/white_line/" + name]:
            raise ValueError(f"Frozen source differs from archived release: {name}")
    alias = "_archived_torch_parallel"
    package = ModuleType(alias)
    package.__path__ = [str(directory)]
    sys.modules[alias] = package
    return importlib.import_module(alias + "._torch_parallel"), hashes


@contextmanager
def select_module(module):
    # Only this standalone single-threaded driver selects a revision. Both use
    # the production wrapper's lazy import; selection is outside timed regions.
    previous = sys.modules[PUBLIC_MODULE]
    sys.modules[PUBLIC_MODULE] = module
    try:
        yield
    finally:
        sys.modules[PUBLIC_MODULE] = previous


def measure_dataset(name, samples, archive, variants, args, stream):
    archived = archive.load_dataset(name)
    rows, calls, motions = [], [], []
    for index, sample in enumerate(samples):
        priors, parents = geometry.projected_inputs(sample, physical_width=args.physical_width)
        identity = archive.verify_input(name, index, sample, priors, parents)
        call = (replay.geometry_input(sample), priors, parents)
        if args.cpu_passes:
            calls.append(call)
            motions.append(sample.motion_h)
        row = dict(**identity, dataset=name, methods={},
                   supplied_visible_parent_count=archived[index]["supplied_visible_parent_count"],
                   occluded_input_pixels=archived[index]["occluded_input_pixels"])
        order = METHODS[::-1] if index % 2 else METHODS
        row["execution_order"] = list(order)
        results = {}
        for method in order:
            variant = variants[method]
            with select_module(variant.module):
                if index == 0:
                    for _ in range(args.warmup_calls):
                        variant.core.process(*call)
                result, timing = geometry.timed_call(variant.core, *call, synchronize=variant.detector.synchronize)
            results[method] = result
            outputs = geometry.output_record(result)
            row["methods"][method] = dict(**timing, outputs=outputs, pipeline_ms=result["timings_ms"],
                observation_stages_ms=replay.observation_stages(outputs),
                synthetic_truth_errors=replay.synthetic_truth_errors(sample, result))
            if geometry.input_fingerprint(sample, priors, parents) != identity["input"]:
                raise ValueError(f"Changed input: {method} {name}/{index}")
        reference = archived[index]["methods"]["torch_parallel"]["outputs"]
        baseline_outputs = row["methods"]["baseline"]["outputs"]
        check = replay.archive_output_comparison(baseline_outputs, reference)
        def reasons(outputs):
            return [(o["observation_diagnostics"] or {}).get("reason") for o in outputs]
        if not check["equal"] or reasons(baseline_outputs) != reasons(reference):
            raise ValueError(f"Frozen output differs from archive {name}/{index}: {check['differing_fields']}")
        row["comparison"] = geometry.compare_outputs(results["baseline"], results["current"], args)
        stream.write(canonical(row) + "\n")
        rows.append(row)
    if len(archived) != len(rows):
        raise ValueError(f"Archived count differs: {name}")
    stream.flush()
    windows = []
    # Retain one dataset's images, masks and small projections only. Evaluation
    # masks/truth live on the generated sample, never in a preloaded timed call.
    def verify_preloads():
        for row, (image, priors, parents), motion in zip(rows, calls, motions, strict=True):
            packet = SimpleNamespace(image=image.image, occlusion_mask=image.occlusion_mask, motion_h=motion)
            if geometry.input_fingerprint(packet, priors, parents) != row["input"]:
                raise ValueError(f"CPU window preload differs: {name}/{row['index']}")
    if args.cpu_passes:
        verify_preloads()
        for subset in ("all", "occluded"):
            indices = [i for i, row in enumerate(rows) if subset == "all" or row["occluded_input_pixels"]]
            if not indices:
                continue
            selected = [calls[i] for i in indices]
            for repeat in range(args.cpu_repeats):
                order = METHODS[::-1] if repeat % 2 else METHODS
                for method in order:
                    variant = variants[method]
                    with select_module(variant.module):
                        variant.detector.synchronize()
                        elapsed = []
                        cpu_begin, begin = process_time(), perf_counter()
                        for _ in range(args.cpu_passes):
                            for call in selected:
                                mark = perf_counter()
                                variant.core.process(*call)
                                variant.detector.synchronize()
                                elapsed.append((perf_counter() - mark) * 1000)
                        cpu_ms = (process_time() - cpu_begin) * 1000
                        wall_ms = (perf_counter() - begin) * 1000
                    windows.append(dict(dataset=name, method=method, subset=subset, repeat=repeat,
                        parent_counts=sorted({rows[i]["supplied_visible_parent_count"] for i in indices}),
                        selected_indices=indices, process_cpu_ms=cpu_ms, whole_window_ms=wall_ms,
                        synchronized_ms=elapsed, calls=len(elapsed)))
        verify_preloads()
    print(f"{name}: checked {len(rows)} frames, {len(windows)} CPU windows", flush=True)
    return rows, windows


def summarize(rows):
    pairs = [dict(methods={"cpu": row["methods"]["baseline"], "candidate": row["methods"]["current"]},
                  comparison=row["comparison"]) for row in rows]
    def paired_latency(group):
        deltas = [r["methods"]["baseline"]["synchronized_wall_ms"] - r["methods"]["current"]["synchronized_wall_ms"]
                  for r in group]
        faster = sum(delta > 0 for delta in deltas)
        return dict(frames=len(group), current_faster_frames=faster,
                    current_faster_fraction=faster/len(group) if group else None,
                    baseline_minus_current_ms=geometry.statistics(deltas))
    paired = {"all_pairs": paired_latency(rows)}
    for first in METHODS:
        paired[first + "_first"] = paired_latency([r for r in rows if r["execution_order"][0] == first])
    return dict(frames=len(rows), timing={method: replay.method_summary(rows, method) for method in METHODS},
                paired_latency=paired,
                geometry=geometry.summarize(pairs)["position"], decisions=replay.decision_changes(rows, *METHODS),
                synthetic_truth=replay.summarize_truth(rows, METHODS))


def summarize_windows(windows):
    summaries = {}
    for method in METHODS:
        subset = [w for w in windows if w["method"] == method]
        times = [t for w in subset for t in w["synchronized_ms"]]
        if times:
            cpu_ms = sum(w["process_cpu_ms"] for w in subset)
            wall_ms = sum(w["whole_window_ms"] for w in subset)
            summaries[method] = dict(calls=len(times), process_cpu_ms_per_call=cpu_ms / len(times),
                cpu_one_core_percent=100 * cpu_ms / wall_ms, synchronized_ms=geometry.statistics(times),
                calls_at_least_10ms=sum(t >= 10 for t in times))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-dir", type=Path, default=ROOT/"experiments/benchmarks/baselines/torch_parallel_v1")
    parser.add_argument("--reference-root", type=Path, default=ROOT/"outputs/torch_builtin_release/formal")
    parser.add_argument("--cpu-passes", type=int, default=3, help="Passes/window, 0 skips CPU windows")
    parser.add_argument("--cpu-repeats", type=int, default=4, help="Counterbalanced CPU windows per subset")
    parser.add_argument("--suites", nargs="+", choices=("seven", "derived", "real", "synthetic"),
                        default=["seven", "derived", "real", "synthetic"])
    args = parser.parse_args()
    if args.cpu_passes < 0 or args.cpu_repeats < 2 or args.cpu_repeats % 2:
        parser.error("Use nonnegative passes and a positive even number of repeats (at least two)")
    archive = replay.ArchiveReference(args.reference_root)
    settings = archive.report["settings"]
    for key in ("physical_width", "real_limit", "live_frames", "real_manifest", "height", "width", "fps",
                "seed", "warmup_calls", "position_tolerance_px", "angle_tolerance_deg", "opencv_threads"):
        setattr(args, key, settings[key])
    args.real_manifest = Path(args.real_manifest)
    cv2.setNumThreads(args.opencv_threads)
    source = execution_sources()
    baseline, hashes = load_baseline(args.baseline_dir, archive)
    current = importlib.import_module(PUBLIC_MODULE)
    args.output.mkdir(parents=True, exist_ok=False)
    variants, startup, allocator, rows, windows = {}, {}, {}, [], []
    try:
        for label, module in zip(METHODS, (baseline, current), strict=True):
            cuda = module.torch.cuda
            device = cuda.current_device()
            before = dict(allocated=cuda.memory_allocated(device), reserved=cuda.memory_reserved(device))
            begin = perf_counter()
            detector = module.get_detector()
            detector.prepare((args.height, args.width, 3))
            startup[label] = (perf_counter() - begin) * 1000
            after = dict(allocated=cuda.memory_allocated(device), reserved=cuda.memory_reserved(device))
            allocator[label] = dict(before=before, after=after, increase={k: after[k]-before[k] for k in before})
            variants[label] = SimpleNamespace(module=module, detector=detector,
                                              core=geometry.GeometryOnlyEstimator("torch_parallel"))
        with (args.output / "frames.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for name, samples in geometry.datasets(args):
                records, batch = measure_dataset(name, samples, archive, variants, args, stream)
                rows.extend(records)
                windows.extend(batch)
    finally:
        for variant in variants.values():
            variant.core.close()
    archive.verify_unchanged()
    if execution_sources() != source or any(file_hash(args.baseline_dir/name) != key for name, key in hashes.items()):
        raise RuntimeError("Source changed during benchmark")
    groups = dict(all=rows, one_line=[r for r in rows if r["supplied_visible_parent_count"] == 1],
        two_lines=[r for r in rows if r["supplied_visible_parent_count"] == 2],
        three_lines=[r for r in rows if r["supplied_visible_parent_count"] == 3],
        seven=[r for r in rows if r["dataset"] == "seven_static"],
        broadcast=[r for r in rows if r["dataset"] == "ts_worldcup"],
        occluded=[r for r in rows if r["occluded_input_pixels"]])
    for count in (1, 3):
        groups[f"occluded_{count}_lines"] = [r for r in groups["occluded"] if r["supplied_visible_parent_count"] == count]
    window_groups = {key: [w for w in windows if w["subset"] == key] for key in ("all", "occluded")}
    for key in ("all", "occluded"):
        for count in (1, 3):
            window_groups[f"{key}_{count}_lines"] = [w for w in window_groups[key] if w["parent_counts"] == [count]]
    report = dict(status="completed", settings=jsonable(vars(args)), runtime=geometry.runtime_metadata(),
        timing_contract="Single caller, alternating revision order. Sync fences wait only for that revision's private detector stream, never the whole device. Inputs, scoring, JSON and startup are outside timed calls. CPU windows preload one dataset at a time, verify fingerprints before/after, and include all process threads.",
        device=detector.torch.cuda.get_device_name(detector.device), torch_version=str(detector.torch.__version__),
        archive_root=str(archive.root), archive_report=str(archive.report_path),
        frozen_source_dir=str(args.baseline_dir.resolve()),
        allocator_bytes=allocator,
        allocator_note="Device PyTorch allocator only, before/after preparing each detector in order baseline then current. The first detector stays resident. Reserved bytes include cached blocks; deltas exclude driver/context and pinned host memory.",
        startup_ms=startup, source_sha256=source, frozen_sha256=hashes, archive_sha256=archive.hashes,
        frames_sha256=file_hash(args.output / "frames.jsonl"), formal={key: summarize(value) for key, value in groups.items()},
        cpu_windows=windows, continuous={key: summarize_windows(value) for key, value in window_groups.items()})
    (args.output / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
