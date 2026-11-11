"""Audit paired independent-latency runs and browse their existing composites.

This reads recorded timings and hashes only. It does not run a segmenter, alter
images, estimate a camera or remeasure either implementation.
"""
from __future__ import annotations

import argparse
from array import array
from datetime import datetime, timezone
import hashlib
import html
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.benchmark_independent_latency import SummaryAccumulator, statistics
from scripts.benchmarks.benchmark_realtime import canonical, file_hash


HELPERS = ("scripts/benchmarks/benchmark_independent_latency.py", "scripts/benchmarks/benchmark_realtime.py",
    "scripts/benchmarks/benchmark_synchronous_ordering.py", "experiments/scenes/full_line_scenes.py")
PRE_EXPERIMENT_HELPERS = ("scripts/benchmarks/benchmark_independent_latency.py", "scripts/benchmarks/benchmark_realtime.py",
    "scripts/benchmarks/benchmark_synchronous_ordering.py", "white_line/full_line_scenes.py")
LEGACY_HELPERS = ("scripts/benchmark_independent_latency.py", "scripts/benchmark_realtime.py",
    "scripts/benchmark_synchronous_ordering.py", "white_line/full_line_scenes.py")
COUNTERS = ("frames", "processed", "failed_frames", "dropped_frames",
    "serial_burst_numeric_exact_frames", "serial_burst_bitwise_exact_frames",
    "historical_compared_frames", "historical_exact_frames")
WORKLOAD_COUNTERS = ("tiles", "block_count", "lsd_calls", "sampled_pixels", "pixel_count",
    "lsd_segments", "retained_edges", "candidate_samples", "deduplicated_samples",
    "native_tiles", "native_fallback_tiles", "paired_samples", "single_edge_samples",
    "duplicate_samples_removed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def contained_path(root, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and not relative.drive and ".." not in relative.parts,
            "Evidence paths must be relative and cannot traverse parents")
    path = (root/relative).resolve()
    require(path.is_relative_to(root) and path != root, "Evidence path escaped its run root")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frame_records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def load_run(root, *, optimized):
    root = Path(root).resolve()
    path, start_path = root/"report.json", root/"execution_start.json"
    report, initial = read_json(path), read_json(start_path)
    require(report.get("schema") == "independent-latency-benchmark-v1", "Unknown run schema")
    require(initial.get("schema") == report["schema"], "Execution-start schema differs")
    require(report.get("status") == "exact", "Run did not finish with exact output status")
    sources = report.get("source_sha256_at_start")
    require(bool(sources) and sources == report.get("source_sha256_at_end"),
            "Run execution sources changed or lack final fingerprints")
    require(initial.get("source_sha256_at_start") == sources, "Start-file source fingerprints differ")
    native = report["native_backend"]
    require(canonical(initial.get("native_backend")) == canonical(native),
            "Start/final native backend records differ")
    files = native.get("files", {})
    for kind, entry in files.items():
        native_path = Path(entry["path"]).resolve()
        require(native_path.is_file() and file_hash(native_path) == entry["sha256"],
                "Native file no longer matches its recorded SHA: "+kind)
    requested = report["settings"].get("backend", native.get("requested"))
    if requested == "native":
        require(native.get("resolved") == "native" and native.get("status", {}).get("available") is True,
                "A native run did not resolve an available native backend")
        require(all(files.get(kind, {}).get("sha256") for kind in ("source", "manifest", "binary")),
                "Native run lacks source/manifest/binary fingerprints")
        if optimized:
            require(native["status"].get("raster_available") is True,
                    "Optimized native run lacks the native raster capability")
    require(report["settings"].get("callers") == 4, "This audit requires four-caller burst runs")
    require(bool(report.get("datasets")), "Run has no datasets")
    helper_paths = next((paths for paths in (HELPERS, PRE_EXPERIMENT_HELPERS, LEGACY_HELPERS)
        if all(sources.get(key) for key in paths)), None)
    require(helper_paths is not None, "Missing driver/helper fingerprints for a complete script layout")
    for key in helper_paths:
        require(bool(sources.get(key)), "Missing driver/helper fingerprint: "+key)
    return dict(root=root, report=report, sources=sources, helper_paths=helper_paths,
        evidence=dict(root=str(root), report_sha256=file_hash(path),
            execution_start_sha256=file_hash(start_path), native_files=files,
            source_start_equals_end=True, native_start_record_equals_final=True,
            native_files_match_at_audit=True,
            native_end_check="driver verifies native bytes after each dataset; start/final records and current files also agree"))


def dataset_record(run, name):
    descriptor = run["report"]["datasets"][name]
    path = contained_path(run["root"], descriptor["report_path"])
    require(file_hash(path) == descriptor["report_sha256"], "Dataset report SHA differs: "+name)
    report = read_json(path)
    require(report.get("schema") == "independent-latency-dataset-v1" and report.get("dataset") == name,
            "Dataset report identity/schema differs: "+name)
    require(canonical(descriptor["summary"]) == canonical(report["summary"]),
            "Run and dataset summaries differ: "+name)
    frames = contained_path(path.parent, report["frames_file"])
    require(file_hash(frames) == report["frames_sha256"], "Frames JSONL SHA differs: "+name)
    return report, frames, dict(report_sha256=file_hash(path), frames_sha256=file_hash(frames))


def validate_frame(row, sequence):
    require(row.get("input_seq") == sequence, "Missing, duplicated or reordered source input sequence")
    sample_input = row["input"]
    payload = {key: value for key, value in sample_input.items() if key != "sha256"}
    digest = hashlib.sha256(canonical(payload).encode()).hexdigest()
    require(sample_input.get("sha256") == digest, "Recorded input digest is inconsistent")
    require(all(row[key] == sample_input[key] for key in ("frame_id", "timestamp_ms", "scene_id")),
            "Returned source identity disagrees with its input record")
    require(row["comparison"]["numeric_exact"] is True and row["comparison"]["bitwise_exact"] is True,
            "A run reports a serial/burst mismatch")
    require(canonical(row["serial_outputs"]) == canonical(row["burst_outputs"]),
            "Serial/burst complete output records differ")
    require(row.get("historical_comparison") is not False, "A frame differs from its historical oracle")
    require(row["burst"]["ordering"]["execution_thread_id"] == row["burst"]["caller_thread_id"],
            "A synchronous API result left its originating caller")


def compare_frame_workloads(before, after, context):
    """Verify measured work across both implementations and both call routes.

    Historical unknowns remain unknown. A currently measured counter cannot be
    discarded by minimal diagnostics when the baseline's full path measured it.
    Timing intervals and lsd_call_source are intentionally outside this check.
    """
    workloads = {label+"."+route: row[route].get("workload")
        for label, row in (("baseline", before), ("optimized", after))
        for route in ("serial", "burst")}
    parent_sets = {label: set(workload["parents"]) for label, workload in workloads.items()
        if isinstance(workload, dict) and isinstance(workload.get("parents"), dict)}
    if parent_sets:
        first_label, first_parents = next(iter(parent_sets.items()))
        for label, parents in parent_sets.items():
            require(parents == first_parents,
                f"Workload observed parents differ: {context} {first_label} versus {label}")
    parents = sorted(set().union(*parent_sets.values())) if parent_sets else []
    scopes = ["totals"]+["parents."+parent for parent in parents]
    unavailable, checked, equalities, required_current = {}, 0, 0, 0
    for scope in scopes:
        for counter in WORKLOAD_COUNTERS:
            location = scope+"."+counter
            values = {}
            for label, workload in workloads.items():
                source = None
                if isinstance(workload, dict):
                    source = workload.get("totals") if scope == "totals" else (
                        workload.get("parents", {}).get(scope[len("parents."):])
                        if isinstance(workload.get("parents"), dict) else None)
                value = source.get(counter) if isinstance(source, dict) else None
                require(value is None or (type(value) is int and value >= 0),
                    f"Workload counter must be a nonnegative integer or unavailable: {context} {label}.{location}")
                values[label] = value
                if value is None:
                    unavailable[label+"."+location] = 1
            if any(values[label] is not None for label in ("baseline.serial", "baseline.burst")):
                for label in ("optimized.serial", "optimized.burst"):
                    require(values[label] is not None,
                        f"Current workload lost a baseline-measured counter: {context} {label}.{location}")
                    required_current += 1
            known = [(label, value) for label, value in values.items() if value is not None]
            if len(known) > 1:
                checked += 1
                anchor_label, anchor_value = known[0]
                for label, value in known[1:]:
                    require(value == anchor_value,
                        f"Workload counter differs: {context} {location}: "
                        f"{anchor_label}={anchor_value}, {label}={value}")
                    equalities += 1
    return dict(counter_locations_compared=checked, matching_counter_equalities=equalities,
        required_current_counter_values=required_current, unavailable_counter_values=unavailable)


def append_ms(series, values):
    if not isinstance(values, dict):
        return
    for key, value in values.items():
        if key.endswith("_ms") and isinstance(value, (float, int)) and not isinstance(value, bool):
            series.setdefault(key, array("d")).append(float(value))


def add_nested(nested, row):
    for route in ("serial", "burst"):
        process = row[route].get("independent_process")
        parent_pool = None if process is None else process.get("worker_process_observers")
        append_ms(nested[route]["parent_pool_elapsed_ms"], parent_pool)
        if isinstance(parent_pool, dict):
            for parent_task in parent_pool.get("workers", []):
                append_ms(nested[route]["parent_task_elapsed_ms"], parent_task)


def route_metrics(summary, nested):
    wall = summary["call_wall_ms"]
    process = summary["independent_process_ms"]
    return dict(call_wall_ms=wall, caller_thread_cpu_ms=summary["caller_thread_cpu_ms"],
        core_total_ms=summary["core_total_ms"],
        deadline_10ms=dict(frames=wall["count"], below_10ms_frames=summary["call_wall_below_10ms_frames"],
            at_or_above_10ms_frames=summary["call_wall_at_or_above_10ms_frames"],
            at_or_above_10ms_ratio=summary["call_wall_at_or_above_10ms_ratio"],
            p95_below_10ms=wall["p95"] is not None and wall["p95"] < 10.,
            p99_below_10ms=wall["p99"] is not None and wall["p99"] < 10.,
            all_frames_below_10ms=wall["count"] > 0 and summary["call_wall_below_10ms_frames"] == wall["count"]),
        slow_frames_10ms=summary["slow_frames_10ms"],
        capacity_wait_ms=process.get("lane_capacity_wait_ms", statistics([])),
        lane_lock_wait_ms=process.get("lane_lock_wait_ms", statistics([])),
        input_copy_ms=process.get("copy_ms", statistics([])),
        caller_output_copy_ms=process.get("caller_output_copy_ms", statistics([])),
        worker_output_copy_ms=process.get("worker_output_copy_ms", statistics([])),
        caller_or_local_stages_elapsed_ms=summary["stages_elapsed_ms"],
        independent_process_ms=process, worker_pipeline=summary["worker_pipeline"],
        observer_task_elapsed_ms=summary["observer_task_elapsed_ms"],
        nested_parent_pool_elapsed_ms={key: statistics(values)
            for key, values in sorted(nested["parent_pool_elapsed_ms"].items())},
        nested_parent_task_elapsed_ms={key: statistics(values)
            for key, values in sorted(nested["parent_task_elapsed_ms"].items())})


def verify_dataset_summary(report, accumulator, label):
    summary = accumulator.finish()
    require(canonical(summary) == canonical(report["summary"]),
            "Recorded summary disagrees with complete frame measurements: "+label)
    count = summary["frames"]
    require(count > 0 and summary["processed"] == count and summary["failed_frames"] == 0 and
            summary["dropped_frames"] == 0 and summary["serial_burst_bitwise_exact_frames"] == count,
            "Run failed the all-frame exact/zero-drop requirement: "+label)
    ingress = report["ingress_snapshot"]["counters"]
    require(ingress["processed"] == count and ingress.get("failed", 0) == 0 and ingress.get("rejected", 0) == 0,
            "Ingress counters disagree with the successful frame records: "+label)
    return summary


def relative_url(path, output):
    try:
        relative = os.path.relpath(path, output).replace("\\", "/")
    except ValueError as error:
        raise ValueError("Audit output and run evidence must share a filesystem drive") from error
    return quote(relative, safe="/.")


def audit_dataset(name, baseline, optimized, output):
    old_report, old_frames, old_evidence = dataset_record(baseline, name)
    new_report, new_frames, new_evidence = dataset_record(optimized, name)
    accumulators = {label: SummaryAccumulator() for label in ("baseline", "optimized")}
    nested = {label: {route: dict(parent_pool_elapsed_ms={}, parent_task_elapsed_ms={})
        for route in ("serial", "burst")} for label in accumulators}
    workload_audit = dict(frames_checked=0, counter_fields=list(WORKLOAD_COUNTERS),
        counter_locations_compared=0, matching_counter_equalities=0,
        required_current_counter_values=0, unavailable_counter_values={},
        policy="known counters must match across baseline/current serial/burst; baseline-measured counters are required on current routes; historical unavailable values remain None, never substituted by zero; timings and lsd_call_source may differ")
    reviews, count = [], 0
    for sequence, (before, after) in enumerate(zip_longest(frame_records(old_frames), frame_records(new_frames))):
        require(before is not None and after is not None, "Before/after frame counts differ: "+name)
        for label, row in (("baseline", before), ("optimized", after)):
            validate_frame(row, sequence)
            accumulators[label].add(row)
            add_nested(nested[label], row)
        require(canonical(before["input"]) == canonical(after["input"]),
                f"Before/after inputs differ: {name} input {sequence}")
        require(canonical(before["burst_outputs"]) == canonical(after["burst_outputs"]),
                f"Before/after complete outputs differ: {name} input {sequence}")
        workload = compare_frame_workloads(before, after, f"{name} input {sequence}")
        workload_audit["frames_checked"] += 1
        for key in ("counter_locations_compared", "matching_counter_equalities", "required_current_counter_values"):
            workload_audit[key] += workload[key]
        for key, value in workload["unavailable_counter_values"].items():
            workload_audit["unavailable_counter_values"][key] = (
                workload_audit["unavailable_counter_values"].get(key, 0)+value)
        old_review, new_review = before.get("review_image"), after.get("review_image")
        require((old_review is None) == (new_review is None), "Before/after review selections differ")
        if old_review is not None:
            old_image = contained_path(old_frames.parent, old_review)
            new_image = contained_path(new_frames.parent, new_review)
            digest = file_hash(old_image)
            require(digest == file_hash(new_image), f"Reference composite JPG differs: {name} input {sequence}")
            reviews.append(dict(input_seq=sequence, frame_id=after["frame_id"],
                scene_id=after["scene_id"], jpg_sha256=digest,
                baseline_image=relative_url(old_image, output), optimized_image=relative_url(new_image, output)))
        count += 1
    summaries = {label: verify_dataset_summary(report, accumulators[label], name+"/"+label)
        for label, report in (("baseline", old_report), ("optimized", new_report))}
    return dict(frames=count, canonical_inputs_exact=True, complete_output_records_exact=True,
        workload_audit=workload_audit,
        reference_composite_jpgs_exact=True, review_images=len(reviews), reviews=reviews,
        baseline_evidence=old_evidence, optimized_evidence=new_evidence,
        baseline_summary=summaries["baseline"], optimized_summary=summaries["optimized"],
        measurements={label: {route: route_metrics(summaries[label][route], nested[label][route])
            for route in ("serial", "burst")} for label in summaries})


def number(value):
    return "—" if value is None else f"{value:.3f}"


def stage_table(title, baseline, optimized):
    rows = []
    for key in sorted(set(baseline) | set(optimized)):
        cells = []
        for values in (baseline.get(key, {}), optimized.get(key, {})):
            cells.extend(number(values.get(item)) for item in ("mean", "p95", "p99", "max"))
        rows.append("<tr><td>"+html.escape(key)+"</td>"+"".join(f"<td>{cell}</td>" for cell in cells)+"</tr>")
    return (f"<h4>{html.escape(title)}</h4><table><thead><tr><th>项目 / ms</th>"
        "<th>基线均值</th><th>基线 P95</th><th>基线 P99</th><th>基线最大</th>"
        "<th>优化均值</th><th>优化 P95</th><th>优化 P99</th><th>优化最大</th></tr></thead><tbody>"+
        "".join(rows)+"</tbody></table>")


def render_html(report):
    parts = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'>",
        "<title>独立白线分割：延迟与输出审核</title><style>body{font:15px system-ui;background:#151b23;color:#e8edf3;margin:28px}table{border-collapse:collapse;width:100%;margin:14px 0}th,td{border:1px solid #394453;padding:7px;text-align:right}th:first-child,td:first-child{text-align:left}details{margin:18px 0}h4{margin-bottom:6px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}.pair img{width:100%;display:block}a{color:#9ed0ff}figure{margin:18px 0}small{color:#acbbcc}</style>",
        "<h1>独立白线分割：延迟与输出审核</h1>",
        "<p>所有输入、完整输出记录与所选 JPG 均已核对。P95/P99 &lt; 10ms 与每帧均 &lt; 10ms 分别列示；首帧、切镜和异常慢帧均保留。连续慢帧以数据集 source input_seq 顺序定义，阈值为 ≥10ms，与线程完成顺序无关。</p>",
        "<p>预览为参考广告覆盖全图的合成实验，并非生产广告布局。七张原图为裁剪 ROI；其派生序列及 synthetic 场景不是真实连续直播验证。每幅预览包含原图、参考广告合成与保护 alpha，点击可查看原图文件。</p>",
        "<p>阶段均为 elapsed wall time。worker 流程包含在 caller roundtrip 内；LSD/SVD 和父线任务计时属于嵌套任务，不能相加成总耗时。— 表示未记录；线程 CPU 计数不能用于推断 GIL 等待。</p>"]
    for name, dataset in report["datasets"].items():
        parts.append(f"<h2>{html.escape(name)} · {dataset['frames']} 帧</h2>")
        work = dataset["workload_audit"]
        parts.append(f"<p>检测工作量逐帧核对：{work['frames_checked']} 帧，"
            f"{work['matching_counter_equalities']} 次实测计数相等。历史未知字段保持不可用；"
            "当前侧必须保留基线已测得的计数，timers 与 lsd_call_source 不参与相等比较。</p>")
        parts.append("<table><tr><th>调用</th><th>均值 ms</th><th>P95 ms</th><th>P99 ms</th><th>最大 ms</th><th>&lt;10ms 帧</th><th>≥10ms 比例</th><th>最长连续慢帧</th><th>P95&lt;10ms</th><th>P99&lt;10ms</th><th>全部帧&lt;10ms</th></tr>")
        for label, display in (("baseline", "基线"), ("optimized", "优化")):
            for route, route_display in (("serial", "单帧独立"), ("burst", "4 caller 突发")):
                metric = dataset["measurements"][label][route]
                wall, deadline = metric["call_wall_ms"], metric["deadline_10ms"]
                parts.append(f"<tr><td>{display} / {route_display}</td><td>{number(wall['mean'])}</td>"
                    f"<td>{number(wall['p95'])}</td><td>{number(wall['p99'])}</td><td>{number(wall['max'])}</td>"
                    f"<td>{deadline['below_10ms_frames']}/{deadline['frames']}</td>"
                    f"<td>{100*deadline['at_or_above_10ms_ratio']:.2f}%</td>"
                    f"<td>{metric['slow_frames_10ms']['longest_run_frames']}</td>"
                    f"<td>{'是' if deadline['p95_below_10ms'] else '否'}</td>"
                    f"<td>{'是' if deadline['p99_below_10ms'] else '否'}</td>"
                    f"<td>{'是' if deadline['all_frames_below_10ms'] else '否'}</td></tr>")
        parts.append("</table><details><summary>阶段 wall time 与嵌套任务明细</summary>")
        for route, display in (("serial", "单帧独立"), ("burst", "4 caller 突发")):
            before, after = (dataset["measurements"][label][route] for label in ("baseline", "optimized"))
            parts.append(f"<h3>{display}</h3>")
            for label, metric in (("基线", before), ("优化", after)):
                runs = metric["slow_frames_10ms"]
                parts.append(f"<p>{label} 慢帧 run 长度分布（长度: 次数）："
                    f"{html.escape(json.dumps(runs['run_length_distribution'], ensure_ascii=False))}；"
                    f"首个最长 run 的 input_seq：{runs['longest_run_start_input_seq']}–"
                    f"{runs['longest_run_end_input_seq']}。</p>")
            for key, title in (("caller_or_local_stages_elapsed_ms", "调用端 / 本地阶段"),
                    ("independent_process_ms", "独立进程传输诊断（部分项目相互包含）"),
                    ("observer_task_elapsed_ms", "父线 LSD / sampling / SVD 任务时长"),
                    ("nested_parent_pool_elapsed_ms", "worker 内父线池传输"),
                    ("nested_parent_task_elapsed_ms", "父线池子任务时长（逐任务样本）")):
                parts.append(stage_table(title, before[key], after[key]))
            parts.append(stage_table("worker 内核心阶段（嵌套于 caller roundtrip）",
                before["worker_pipeline"]["stages_elapsed_ms"], after["worker_pipeline"]["stages_elapsed_ms"]))
        parts.append("</details>")
        for review in dataset["reviews"]:
            caption = f"{review['scene_id']} · input_seq={review['input_seq']} · frame_id={review['frame_id']} · JPG SHA 相同"
            parts.append(f"<figure><figcaption>{html.escape(caption)}</figcaption><div class='pair'>")
            for key, label in (("baseline_image", "基线"), ("optimized_image", "优化")):
                url = html.escape(review[key], quote=True)
                parts.append(f"<div><small>{label}</small><a href='{url}' target='_blank' rel='noopener'><img loading='lazy' src='{url}'></a></div>")
            parts.append("</div></figure>")
    parts.append("</html>")
    return "\n".join(parts)


def audit(baseline_root, optimized_root, output):
    output = Path(output).resolve()
    require(not (output/"audit.json").exists() and not (output/"index.html").exists(),
            "Refusing to overwrite an existing audit or review page")
    baseline = load_run(baseline_root, optimized=False)
    optimized = load_run(optimized_root, optimized=True)
    require(set(baseline["report"]["datasets"]) == set(optimized["report"]["datasets"]),
            "Before/after dataset sets differ")
    helper_paths = baseline["helper_paths"]
    require(optimized["helper_paths"] == helper_paths, "Before/after benchmark script layouts differ")
    helpers = {key: baseline["sources"][key] for key in helper_paths}
    require(all(optimized["sources"][key] == digest for key, digest in helpers.items()),
            "Before/after benchmark driver, helper or generator differs")
    require(file_hash(ROOT/HELPERS[0]) == helpers[helper_paths[0]], "Audit uses a different benchmark driver")
    report = dict(schema="independent-latency-audit-v1", created_utc=datetime.now(timezone.utc).isoformat(),
        auditor_sha256=file_hash(Path(__file__)), identical_helpers_sha256=helpers,
        baseline=baseline["evidence"], optimized=optimized["evidence"], datasets={},
        semantics=dict(source="each run start/end sources must match; algorithm libraries may differ between baseline and optimized",
            output="full recorded geometry/status/bbox and array SHA/dtype/shape equality, plus existing JPG bytes; no pixels are rerendered",
            workload="actual totals and per-parent block/pixel/LSD/sample/native counters must match across baseline/current and serial/burst when recorded; historical unknowns remain unavailable; current diagnostics cannot omit baseline-measured counts",
            timing="all frames retained; isolated serial and four-caller wall latency reported separately",
            tails="P95/P99 and >=10ms ratios are recomputed from all records; consecutive slow-frame runs and their distributions use source input_seq, not thread completion order",
            nested="caller roundtrip includes worker computation; worker/parent task timers overlap and must not be added",
            missing="unrecorded copy/wait subtimers remain unavailable, not zero",
            preview="reference full-coverage ad, not production placement; synthetic/cropped/derived samples are not real continuous-broadcast validation"))
    totals = {label: {key: 0 for key in COUNTERS} for label in ("baseline", "optimized")}
    for name in baseline["report"]["datasets"]:
        dataset = audit_dataset(name, baseline, optimized, output)
        report["datasets"][name] = dataset
        for label in totals:
            for key in COUNTERS:
                totals[label][key] += dataset[label+"_summary"][key]
    for label, run in (("baseline", baseline), ("optimized", optimized)):
        require(canonical(totals[label]) == canonical(run["report"]["summary"]),
                "Run totals disagree with its verified datasets: "+label)
    report["summary"] = dict(frames=totals["optimized"]["frames"],
        exact_input_frames=totals["optimized"]["frames"], exact_output_frames=totals["optimized"]["frames"],
        jpgs_compared=sum(dataset["review_images"] for dataset in report["datasets"].values()),
        failed_frames=0, dropped_frames=0, status="exact")
    output.mkdir(parents=True, exist_ok=True)
    (output/"index.html").write_text(render_html(report), encoding="utf-8", newline="\n")
    report["review_page_sha256"] = file_hash(output/"index.html")
    (output/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
        encoding="utf-8", newline="\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit(args.baseline, args.optimized, args.output)
    print(canonical(report["summary"]))
    return report


if __name__ == "__main__":
    main()
