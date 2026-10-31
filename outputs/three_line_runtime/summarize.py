"""Read-only post-run audit of the three-line synchronous benchmarks.

Run only after the performance processes have ended. This script imports no
runtime detector, creates no input images and never changes benchmark records.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path


REGIONS = ("center_midline", "left_penalty_front", "right_penalty_front")
COUNTERS = ("block_count", "pixel_count", "lsd_calls", "lsd_segments",
            "retained_edges", "candidate_samples", "deduplicated_samples",
            "paired_samples", "single_edge_samples", "duplicate_samples_removed",
            "native_tiles", "native_fallback_tiles")
DATASET = "synthetic_1920x1080_three_line"
BASE = Path(__file__).resolve().parent
REPOSITORY = BASE.parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def signature(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def stats(values):
    values = sorted(float(x) for x in values)
    if not values:
        return {"count": 0, "mean": None, "min": None, "p50": None,
                "p95": None, "p99": None, "max": None}

    def percentile(q):
        location = (len(values) - 1) * q
        left = int(math.floor(location))
        right = int(math.ceil(location))
        return values[left] + (values[right] - values[left]) * (location - left)

    return dict(count=len(values), mean=math.fsum(values) / len(values),
                min=values[0], p50=percentile(.5), p95=percentile(.95),
                p99=percentile(.99), max=values[-1])


def tails(sequence_values):
    ordered = sorted(sequence_values)
    runs, current, previous = [], [], None
    for sequence, elapsed in ordered:
        if elapsed >= 10.:
            if current and sequence != previous + 1:
                runs.append(current)
                current = []
            current.append(sequence)
        elif current:
            runs.append(current)
            current = []
        previous = sequence
    if current:
        runs.append(current)
    longest = max(runs, key=len, default=[])
    count = sum(len(run) for run in runs)
    return dict(threshold_ms=10., count=count, ratio=count / len(ordered) if ordered else None,
                source_order="input_seq", slow_run_count=len(runs),
                longest_consecutive=len(longest),
                first_longest_start=longest[0] if longest else None,
                first_longest_end=longest[-1] if longest else None,
                run_length_distribution=dict(sorted(Counter(map(len, runs)).items())))


def number_fields(tree, prefix=""):
    if not isinstance(tree, dict):
        return
    for key, value in tree.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            yield name, value
        elif isinstance(value, dict):
            yield from number_fields(value, name)


def recursive_values(tree, key):
    if isinstance(tree, dict):
        if key in tree:
            yield tree[key]
        for value in tree.values():
            yield from recursive_values(value, key)
    elif isinstance(tree, list):
        for value in tree:
            yield from recursive_values(value, key)


def transformed(point, matrix):
    if matrix is None:
        return point
    x, y = point
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    return [(matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator,
            (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator]


def line_length(endpoints):
    return math.hypot(endpoints[1][0] - endpoints[0][0],
                      endpoints[1][1] - endpoints[0][1])


def clipped_length(points, width, height, expansion=16.):
    lower, upper = 0., 1.
    for axis, maximum in ((0, width - 1 + expansion), (1, height - 1 + expansion)):
        begin = points[0][axis]
        change = points[1][axis] - begin
        if abs(change) < 1e-12:
            if begin < -expansion or begin > maximum:
                return 0.
        else:
            ends = sorted(((-expansion - begin) / change, (maximum - begin) / change))
            lower, upper = max(lower, ends[0]), min(upper, ends[1])
    return max(0., upper - lower) * line_length(points)


def check_source(report, start, errors):
    first, final = report.get("source_sha256_at_start"), report.get("source_sha256_at_end")
    if not first or not final:
        errors.append("missing complete source start/end hashes")
    if first != final:
        errors.append("execution source hashes changed during run")
    if start.get("source_sha256_at_start") != first:
        errors.append("execution_start source differs from final report start source")
    missing, changed = [], []
    for relative, expected in (final or {}).items():
        path = REPOSITORY / relative
        if not path.is_file():
            missing.append(relative)
        elif digest(path) != expected:
            changed.append(relative)
    if missing or changed:
        errors.append("execution source differs from current checkout")
    return dict(count=len(first or {}), start_end_equal=bool(first) and first == final,
                execution_start_equal=start.get("source_sha256_at_start") == first,
                current_checkout_missing=missing, current_checkout_changed=changed,
                start_manifest_sha256=signature(first), end_manifest_sha256=signature(final))


def load_run(name, expected_frames):
    root = BASE / name
    dataset_root = root / DATASET
    report_path = root / "report.json"
    data_report_path = dataset_root / "report.json"
    start_path = root / "execution_start.json"
    frames_path = dataset_root / "frames.jsonl"
    required = (report_path, data_report_path, start_path, frames_path)
    if not all(path.is_file() for path in required):
        return None, None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    data_report = json.loads(data_report_path.read_text(encoding="utf-8"))
    start = json.loads(start_path.read_text(encoding="utf-8"))
    errors, rows = [], {}
    length_values = {key: defaultdict(list) for key in REGIONS}
    workload_values = {mode: {key: defaultdict(list) for key in REGIONS}
                       for mode in ("serial", "burst")}
    total_workload = {mode: defaultdict(list) for mode in ("serial", "burst")}
    timing_values = {mode: defaultdict(list) for mode in ("serial", "burst")}
    routes = {mode: Counter() for mode in ("serial", "burst")}
    parent_worker_routes = {mode: Counter() for mode in ("serial", "burst")}
    actual_observed = Counter()
    previews = []
    h = hashlib.sha256()
    with frames_path.open("rb") as handle:
        for raw in handle:
            h.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            seq = row["input_seq"]
            if seq in rows:
                errors.append(f"duplicate input_seq {seq}")
            observed = row.get("observed_parents")
            actual_observed[str(observed)] += 1
            if observed != 3:
                errors.append(f"input {seq}: observed_parents={observed}")
            serial_outputs = row.get("serial_outputs")
            burst_outputs = row.get("burst_outputs")
            if serial_outputs != burst_outputs or not row.get("comparison", {}).get("bitwise_exact"):
                errors.append(f"input {seq}: serial/burst full output differs")
            summaries = {}
            for mode in ("serial", "burst"):
                outputs = row.get(f"{mode}_outputs", [])
                ids = [output.get("region_id") for output in outputs]
                if ids != list(REGIONS):
                    errors.append(f"input {seq}/{mode}: region identities differ")
                if sum(output.get("arrays", {}).get("protection_alpha") is not None
                       and output.get("status") == "protected" for output in outputs) != 3:
                    errors.append(f"input {seq}/{mode}: not three protected alphas")
                detail = row.get(mode, {})
                for key, value in number_fields(detail.get("stages_elapsed_ms", {})):
                    timing_values[mode]["caller_stages." + key].append(value)
                nested = detail.get("worker_pipeline") or {}
                for key, value in number_fields(nested.get("stages_elapsed_ms", {})):
                    timing_values[mode]["worker_nested_stages." + key].append(value)
                timing_values[mode]["call_wall_ms"].append(detail["call_wall_ms"])
                for key in ("core_total_ms", "caller_thread_cpu_ms"):
                    if detail.get(key) is not None:
                        timing_values[mode][key].append(detail[key])
                process = detail.get("independent_process") or {}
                for key, value in process.items():
                    if key.endswith("_ms") and isinstance(value, (int, float)):
                        timing_values[mode]["frame_transport." + key].append(value)
                pool = (process.get("worker_process_observers") or
                        detail.get("process_observers") or {})
                route = pool.get("effective_granularity")
                routes[mode][str(route)] += 1
                if route != "parent":
                    errors.append(f"input {seq}/{mode}: effective_granularity={route}")
                for worker in pool.get("workers", []):
                    parent_worker_routes[mode][f"parent{worker.get('parent_index')}->worker{worker.get('worker_index')}"] += 1
                for key in ("ipc_wall_ms", "total_ms", "copy_ms", "flush_ms"):
                    if key in pool:
                        timing_values[mode]["observer_pool_nested." + key].append(pool[key])
                workload = detail.get("workload") or {}
                parents = workload.get("parents") or {}
                if set(parents) != set(REGIONS):
                    errors.append(f"input {seq}/{mode}: missing parent workload")
                summaries[mode] = {"parents": {}, "totals": {}}
                for parent in REGIONS:
                    summaries[mode]["parents"][parent] = {}
                    for key in COUNTERS:
                        value = parents.get(parent, {}).get(key)
                        if value is None:
                            errors.append(f"input {seq}/{mode}/{parent}: missing {key}")
                        else:
                            workload_values[mode][parent][key].append(value)
                        summaries[mode]["parents"][parent][key] = value
                for key in COUNTERS:
                    value = workload.get("totals", {}).get(key)
                    summaries[mode]["totals"][key] = value
                    if value is not None:
                        total_workload[mode][key].append(value)
                    values = [parents.get(parent, {}).get(key) for parent in REGIONS]
                    if value is None or any(x is None for x in values) or sum(values) != value:
                        errors.append(f"input {seq}/{mode}: {key} total mismatches parents")
            if summaries["serial"] != summaries["burst"]:
                errors.append(f"input {seq}: serial/burst workload differs")
            metadata = row.get("source_metadata", {})
            truth = metadata.get("truth", {})
            transform = metadata.get("benchmark_view_transform")
            height, width = row["input"]["image"]["shape"][:2]
            for kind in ("parent", "child"):
                points = truth.get(kind + "_endpoints_px")
                if not isinstance(points, list) or len(points) != 3:
                    errors.append(f"input {seq}: missing truth {kind} endpoints")
                    continue
                for parent, endpoints in zip(REGIONS, points):
                    projected = [transformed(point, transform) for point in endpoints]
                    length_values[parent][kind + "_raw_truth_length_px"].append(line_length(endpoints))
                    length_values[parent][kind + "_input_view_length_px"].append(line_length(projected))
                    length_values[parent][kind + "_visible_expansion16_length_px"].append(
                        clipped_length(projected, width, height))
            image = row.get("review_image")
            if image:
                path = dataset_root / image
                if not path.is_file():
                    errors.append(f"input {seq}: review image missing")
                else:
                    previews.append(dict(input_seq=seq,
                                         path=path.relative_to(BASE).as_posix(), sha256=digest(path)))
            rows[seq] = dict(input=row["input"],
                serial_output=serial_outputs, burst_output=burst_outputs,
                workload=summaries, times={mode: row[mode]["call_wall_ms"] for mode in ("serial", "burst")})
    frames_sha = h.hexdigest()
    if frames_sha != data_report.get("frames_sha256"):
        errors.append("frames SHA differs from dataset report")
    if len(rows) != expected_frames or sorted(rows) != list(range(expected_frames)):
        errors.append("input sequences do not cover expected complete frame range")
    for key in ("failed_frames", "dropped_frames"):
        if data_report.get("summary", {}).get(key) != 0:
            errors.append(f"dataset {key} is not zero")
    source = check_source(report, start, errors)
    native = report.get("native_backend", {}).get("status", {})
    native_values = list(recursive_values(data_report, "native_binary_sha256"))
    native_values += [native.get("binary_sha256")]
    native_hashes = sorted(set(x for x in native_values if x))
    if not native_hashes or len(native_hashes) != 1:
        errors.append("missing or inconsistent worker DLL SHA")
    binary_path = native.get("binary_path")
    native_current_match = bool(binary_path and Path(binary_path).is_file()
                                and digest(Path(binary_path)) in native_hashes)
    if not native_current_match:
        errors.append("current DLL differs or unavailable")
    result = dict(name=name, settings=report.get("settings"),
        frame_count=len(rows), observed_parents=dict(actual_observed),
        errors=errors, passed=not errors, source=source,
        native=dict(binary_sha256=native_hashes, current_binary_matches=native_current_match),
        files={str(path.relative_to(BASE)).replace("\\", "/"): digest(path)
               for path in required},
        route_counts={mode: dict(value) for mode, value in routes.items()},
        parent_worker_assignments={mode: dict(value) for mode, value in parent_worker_routes.items()},
        timing_ms={mode: {key: stats(values) for key, values in entries.items()}
                   for mode, entries in timing_values.items()},
        latency_tail={mode: tails([(seq, row["times"][mode]) for seq, row in rows.items()])
                      for mode in ("serial", "burst")},
        parent_workload={mode: {parent: {key: stats(values) for key, values in entries.items()}
                               for parent, entries in parents.items()}
                         for mode, parents in workload_values.items()},
        total_workload={mode: {key: stats(values) for key, values in entries.items()}
                        for mode, entries in total_workload.items()},
        projected_truth_lengths_px={parent: {key: stats(values) for key, values in entries.items()}
                                    for parent, entries in length_values.items()},
        review_images=previews)
    return result, rows


def cross_compare(first, second):
    errors = []
    if set(first) != set(second):
        errors.append("different input sequence sets")
    compared = 0
    for seq in sorted(set(first) & set(second)):
        a, b = first[seq], second[seq]
        for key in ("input", "serial_output", "burst_output", "workload"):
            if canonical(a[key]) != canonical(b[key]):
                errors.append(f"input {seq}: {key} differs")
        compared += 1
    return dict(compared_frames=compared, passed=not errors, errors=errors,
                scope="full input records; region status/bbox/geometry/all array hashes; all measured workload counters")


def write_index(summary):
    parts = ["<!doctype html><meta charset=utf-8><title>三线同步白线模块实测</title>",
             "<style>body{font:16px system-ui;max-width:1300px;margin:30px auto;padding:0 20px}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #bbb}img{width:100%;height:auto}pre{white-space:pre-wrap}</style>",
             "<h1>三线同步白线模块实测</h1>",
             "<p>1080p 已知标定合成数据；不是实际直播标定验证。每组600帧，逐帧独占与四线程同步调用分别测量。视频生成、预热、显式进程启动、相机估计、广告绘制和评分写盘不在计时；本帧复制、内部通信、计算、结果返回和并发资源等待在计时内。</p>",
             "<p>worker 子阶段嵌套于 caller 同步等待，不能与 caller 阶段重复相加。所有首帧、切镜、慢帧均保留。完整证据见 <a href='summary.json'>summary.json</a>。</p>",
             "<table><tr><th>配置</th><th>调用</th><th>均值ms</th><th>P95ms</th><th>P99ms</th><th>最大ms</th><th>≥10ms</th><th>最长慢帧串</th></tr>"]
    for name, run in summary["runs"].items():
        for mode in ("serial", "burst"):
            s = run["timing_ms"][mode]["call_wall_ms"]
            t = run["latency_tail"][mode]
            parts.append(f"<tr><td>{html.escape(name)}</td><td>{mode}</td>" +
                         "".join(f"<td>{s[key]:.3f}</td>" for key in ("mean", "p95", "p99", "max")) +
                         f"<td>{t['count']}/{run['frame_count']}</td><td>{t['longest_consecutive']}</td></tr>")
    parts.append("</table>")
    for name, run in summary["runs"].items():
        parts.append(f"<h2>{html.escape(name)}：通过={run['passed']}</h2>")
        for preview in run["review_images"]:
            target = html.escape(preview["path"], quote=True)
            parts.append(f"<p>input_seq={preview['input_seq']}</p><a href='{target}'><img src='{target}'></a>")
    (BASE / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-frames", type=int, default=600)
    args = parser.parse_args()
    runs, records, unavailable = {}, {}, []
    for name in ("observers2", "observers3"):
        run, rows = load_run(name, args.expected_frames)
        if run is None:
            unavailable.append(name)
        else:
            runs[name], records[name] = run, rows
    if not runs:
        raise SystemExit("No completed three-line run; finish performance measurement before analysis")
    cross = cross_compare(records["observers2"], records["observers3"]) if len(records) == 2 else None
    source_native_equal = None
    if len(runs) == 2:
        a, b = runs["observers2"], runs["observers3"]
        source_native_equal = dict(
            execution_source_equal=a["source"]["start_manifest_sha256"] == b["source"]["start_manifest_sha256"],
            native_binary_equal=a["native"]["binary_sha256"] == b["native"]["binary_sha256"])
    passed = all(run["passed"] for run in runs.values()) and (cross is None or cross["passed"])
    if source_native_equal is not None:
        passed = passed and all(source_native_equal.values())
    summary = dict(schema="three-line-runtime-audit-v1", created_utc=datetime.now(timezone.utc).isoformat(),
        tool_sha256=digest(Path(__file__)), passed=passed, unavailable_runs=unavailable,
        scope="known-calibration synthetic three-parent frames, not real broadcast validation",
        timing_note="caller stages and nested worker/observer durations must not be added together",
        excluded_from_timing=["input synthesis", "width warmup", "explicit startup/input preparation",
                              "camera estimation", "ad rendering", "scoring and file writes"],
        runs=runs, cross_configuration=cross, cross_source_native=source_native_equal)
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    write_index(summary)
    for name, run in runs.items():
        print(name, "frames", run["frame_count"], "passed", run["passed"], "errors", len(run["errors"]))
        for mode in ("serial", "burst"):
            s = run["timing_ms"][mode]["call_wall_ms"]
            t = run["latency_tail"][mode]
            print(mode, "/".join(f"{s[key]:.3f}" for key in ("mean", "p95", "p99", "max")),
                  "slow", t["count"], "longest", t["longest_consecutive"])
        for error in run["errors"][:8]:
            print("ERROR", error)
    print("cross", cross, "source/native", source_native_equal, "overall_passed", passed)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
