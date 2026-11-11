"""No-scoring timing diagnostic against an explicitly captured source tree."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter, process_time

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite timing probe")
    sys.path.insert(0, str(args.source_root.resolve()))
    from experiments.evaluation.evaluate_refined import SessionAlgorithms
    from experiments.scenes.full_line_scenes import iter_full_line_sequence
    import white_line.full_line
    cv2.setNumThreads(1)
    np.linalg.solve(np.eye(2), np.ones(2))
    blas = []
    for dll in (Path(np.__file__).resolve().parent.parent / "numpy.libs").glob("*openblas*.dll"):
        lib = ctypes.CDLL(str(dll))
        for symbol in ("scipy_openblas_get_num_threads64_", "openblas_get_num_threads64_", "openblas_get_num_threads"):
            try:
                function = getattr(lib, symbol)
                function.argtypes, function.restype = [], ctypes.c_int
                blas.append(dict(path=str(dll), symbol=symbol, threads=function()))
                break
            except AttributeError:
                continue
    runner = SessionAlgorithms(tuple(args.methods))
    rows, live_index = [], 0
    total_start, total_cpu = perf_counter(), process_time()
    for sample in iter_full_line_sequence("projection_jitter", warmup_frames=18, live_frames=30, shape=(1080,1920), fps=30., seed=20261027):
        runner.prepare(sample)
        if sample.phase != "live":
            continue
        shift = live_index % len(args.methods)
        order = args.methods[shift:] + args.methods[:shift]
        for method in order:
            start, cpu = perf_counter(), process_time()
            result = runner.process(method, sample)
            cpu_ms, wall_ms = (process_time()-cpu)*1000., (perf_counter()-start)*1000.
            rows.append(dict(live_index=live_index, method=method, wall_ms=wall_ms, process_cpu_ms=cpu_ms))
            del result
        live_index += 1
    summary = {}
    for method in args.methods:
        subset = [r for r in rows if r["method"] == method]
        summary[method] = {key: dict(mean=float(np.mean([r[key] for r in subset])), p95=float(np.percentile([r[key] for r in subset],95))) for key in ("wall_ms", "process_cpu_ms")}
    report = dict(schema="refined-no-scoring-timing-probe-v1", source_root=str(args.source_root.resolve()),
        full_line_module=white_line.full_line.__file__, full_line_sha256=hashlib.sha256(Path(white_line.full_line.__file__).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), python=sys.executable,
        opencv=cv2.__version__, opencv_threads=cv2.getNumThreads(), numpy=np.__version__, numpy_module=np.__file__,
        thread_environment={key:os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS")},
        native_openblas=blas, wall_total_ms=(perf_counter()-total_start)*1000., process_cpu_total_ms=(process_time()-total_cpu)*1000.,
        note="Only process calls timed; no pixel metrics, composite, alpha union, image/video encoding or per-frame source hashing. Input generation/warmup remains outside call measurements.",
        summary=summary, rows=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding="utf-8",newline="\n")
    print(json.dumps({"native_openblas":blas,"summary":summary},indent=2))


if __name__ == "__main__":
    main()
