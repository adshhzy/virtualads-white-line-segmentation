"""Audit numerical compatibility and compare source-aligned mode diagnostics.

Uses saved hashes/geometry, never inference timing. Jitter here measures adjacent
geometry after known generated motion, not real broadcast ground-truth accuracy.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.benchmark_realtime import file_hash, statistics
from experiments.evaluation.evaluate_full_line import geometry_changes


def load_run(root):
    report = json.loads((root/"report.json").read_text(encoding="utf-8"))
    assert report["status"] == "exact"
    datasets = {}
    for name, entry in report["datasets"].items():
        path = root/entry["report_path"]
        assert file_hash(path) == entry["report_sha256"], str(path)
        dataset = json.loads(path.read_text(encoding="utf-8"))
        frames = path.parent/dataset["frames_file"]
        assert file_hash(frames) == dataset["frames_sha256"], str(frames)
        rows = [json.loads(line) for line in frames.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == dataset["summary"]["frames"]
        assert len(rows) == dataset["summary"]["bitwise_exact_frames"]
        datasets[name] = (dataset, rows)
    return report, datasets


def geometry_record(values):
    if values is None:
        return None
    return dict(p0=values[:2], p1=values[2:4], width0=values[4], width1=values[5])


def jitter(rows):
    previous = None
    normal, angle = [], []
    for row in rows:
        if previous is not None and row["scene_id"] == previous["scene_id"] and not row["input"]["force_cut"]:
            motion = row.get("evaluation_motion_h")
            for old, new in zip(previous["synchronous_outputs"], row["synchronous_outputs"]):
                metrics = geometry_changes(geometry_record(old["geometry"]["protection_geometry"]),
                    geometry_record(new["geometry"]["protection_geometry"]), motion)
                if metrics["available"]:
                    normal.append(metrics["normal_endpoint_mae_px"])
                    angle.append(metrics["angle_change_degrees"])
        previous = row
    return dict(normal_endpoint_change_px=statistics(normal), angle_change_degrees=statistics(angle))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ordered", type=Path, required=True)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT/"outputs/synchronous_ordering_release")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    ordered, ordered_data = load_run(args.ordered)
    independent, independent_data = load_run(args.independent)
    baseline, baseline_data = load_run(args.baseline)
    assert ordered["source_sha256_at_start"] == ordered["source_sha256_at_end"]
    assert independent["source_sha256_at_start"] == independent["source_sha256_at_end"]
    assert ordered["source_sha256_at_start"] == independent["source_sha256_at_start"]
    assert set(ordered_data) == set(independent_data) == set(baseline_data)
    report = dict(schema="processing-modes-audit-v1", baseline_tag="synchronous-ordering-v1",
        ordered_compatible_frames=0, independent_fresh_state_exact_frames=0, datasets={},
        timing_note="Independent core time includes shared observer resource contention; resource wait is a subset of observation time.",
        jitter_note="Adjacent generated frames aligned by their supplied known motion. No pixel ground truth for seven photos; not real-live stability proof.",
        report_sha256={key:file_hash(path/"report.json") for key,path in
            (("ordered",args.ordered),("independent",args.independent),("baseline",args.baseline))})
    cards = []
    for name, (ordered_summary, rows) in ordered_data.items():
        other_summary, other = independent_data[name]
        _, old = baseline_data[name]
        assert len(rows) == len(other) == len(old)
        for a,b,c in zip(rows,other,old):
            assert a["input"] == b["input"] == c["input"], (name,a["input_seq"],"inputs")
            assert a["synchronous_outputs"] == c["synchronous_outputs"], (name,a["input_seq"],"ordered changed")
            assert b["comparison"]["bitwise_exact"], (name,b["input_seq"],"independent changed")
            assert b["ordering"]["ordering_wait_ms"] == 0
            for x,y in zip(a["synchronous_outputs"],b["synchronous_outputs"]):
                gx,gy = x["geometry"]["protection_geometry"], y["geometry"]["protection_geometry"]
                assert (gx is None) == (gy is None)
                if gx is not None:
                    assert gx[-2:] == gy[-2:], "Projected widths changed across modes"
            if "review_image" in a:
                assert "review_image" in b
                left = (args.ordered/name/a["review_image"]).resolve().relative_to(args.output.resolve()).as_posix()
                right = (args.independent/name/b["review_image"]).resolve().relative_to(args.output.resolve()).as_posix()
                cards.append(f'<section><h2>{html.escape(name)} / {a["input_seq"]}</h2>'
                    f'<p>Ordered</p><img src="{left}"><p>Independent</p><img src="{right}"></section>')
        report["ordered_compatible_frames"] += len(rows)
        report["independent_fresh_state_exact_frames"] += len(other)
        report["datasets"][name] = dict(frames=len(rows),
            ordered_jitter=jitter(rows), independent_jitter=jitter(other),
            ordered_timing=ordered_summary["summary"], independent_timing=other_summary["summary"],
            independent_max_core_calls=other_summary["max_core_calls_in_parallel"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (args.output/"index.html").write_text('<!doctype html><meta charset="utf-8">'
        '<style>body{background:#151a23;color:#eee;font:16px sans-serif;margin:24px}img{max-width:100%}'
        'section{border-top:1px solid #456;margin-top:32px}</style><h1>Ordered / independent frame modes</h1>'
        '<p>Same input, fixed widths and reference full-coverage ad. Compositing/QA outside inference timers.</p>'
        '<p>Seven photos have cropped context; 1080p views are synthetic. See <a href="audit.json">audit and timing</a>.</p>'
        +"\n".join(cards),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "datasets"}))
    return report


if __name__ == "__main__":
    main()
