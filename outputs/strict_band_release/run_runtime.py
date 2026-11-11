"""Execute the prospectively fixed latency runs sequentially, never in parallel."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "outputs/strict_band_release"
BASELINE = RELEASE / "baseline/source_snapshot"
COMMON = {"independent_workers": 4, "observer_granularity": "auto", "tile_group_size": 2,
          "diagnostics_level": "minimal", "raster_backend": "native",
          "observer_options": {"backend": "native", "compute_uncertainty": False}}
JOBS = (("primary", "baseline", 600, ("one", "two")),
        ("primary", "current", 600, ("two", "one")),
        ("reverse_repeat", "current", 240, ("one", "two")),
        ("reverse_repeat", "baseline", 240, ("two", "one")))
records = []
for round_name, method, frames, views in JOBS:
    source = BASELINE if method == "baseline" else ROOT
    folder = RELEASE / "runtime" / round_name
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / method
    if output.exists():
        raise FileExistsError("Refusing to replace latency evidence: " + str(output))
    command = [sys.executable, str(source / "scripts/benchmarks/benchmark_independent_latency.py"),
        "--output", str(output), "--suites", "synthetic", "--views", *views,
        "--case", "zoom_cut_occlusion", "--live-frames", str(frames), "--warmup-frames", "18",
        "--width", "1920", "--height", "1080", "--fps", "30", "--seed", "20261030",
        "--backend", "native", "--observer-workers", "3", "--observer-execution", "process",
        "--opencv-threads", "1", "--callers", "4", "--prepare-inputs",
        "--core-options-json", json.dumps(COMMON, separators=(",", ":"))]
    print(f"Starting {round_name}/{method}: {frames} frames per view, {views}", flush=True)
    log = folder / (method + ".log")
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=source, stdout=stream, stderr=subprocess.STDOUT)
    record = dict(round=round_name, method=method, frames_per_view=frames,
                  views=list(views), command=command, returncode=result.returncode,
                  output=str(output), log=str(log))
    records.append(record)
    (RELEASE / "runtime/execution.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if result.returncode:
        print(log.read_text(encoding="utf-8")[-8000:], flush=True)
        raise SystemExit(result.returncode)
    print(f"Completed {round_name}/{method}", flush=True)
print("All four latency jobs completed", flush=True)
