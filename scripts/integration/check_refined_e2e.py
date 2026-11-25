"""Measure current CPU segmentation -> local ROI masks -> CUDA NumPy output.

The GPU interpreter is PASTE_GPU_PYTHON (or the workspace GPU environment).
Its lack of OpenCV is handled by a persistent CPU interpreter and bounded
shared memory, never by installing into either environment. Generation/decode,
width calibration and the first renderer warmup frames are outside steady live
statistics. Measured latency includes command/response IPC, CPU segmentation,
local-alpha packing, render dictionary/material preparation, local ROI upload,
the real ImageRenderer call and its synchronized independent NumPy output.
This is an integration fixture, not camera decode/encode/network latency.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Thread
from time import perf_counter
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stats(values):
    values = np.asarray(values, np.float64)
    return dict(count=len(values), mean=float(values.mean()) if len(values) else None,
                p50=float(np.percentile(values, 50)) if len(values) else None,
                p95=float(np.percentile(values, 95)) if len(values) else None,
                max=float(values.max()) if len(values) else None)


def layout_for(shape):
    height, width = map(int, shape)
    specs = [("frame", (height, width, 3), np.uint8), ("ad", (height, width, 3), np.uint8),
             ("ad_alpha", (height, width), np.float32), ("foreground", (height, width), np.float32),
             ("roi_storage", (3 * height * width,), np.float32)]
    offset, layout = 0, {}
    for name, dimensions, dtype in specs:
        offset = (offset + 63) // 64 * 64
        size = int(np.prod(dimensions)) * np.dtype(dtype).itemsize
        layout[name] = dict(shape=list(dimensions), dtype=np.dtype(dtype).str, offset=offset, nbytes=size)
        offset += size
    return layout, offset


def shared_arrays(block, layout):
    return {key: np.ndarray(tuple(spec["shape"]), np.dtype(spec["dtype"]), buffer=block.buf, offset=spec["offset"])
            for key, spec in layout.items()}


def local_regions(storage, descriptors, shape):
    """Reconstitute only the actual local ROI payload, with strict bounds."""
    regions = []
    for item in descriptors:
        if item["bbox"] is None:
            continue
        x0, y0, x1, y1 = map(int, item["bbox"])
        if not (0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0]):
            raise ValueError("Invalid local ROI coordinates")
        count = (x1 - x0) * (y1 - y0)
        start = int(item["offset_elements"])
        if start < 0 or start + count > storage.size or count != item["elements"]:
            raise ValueError("Invalid shared local ROI slice")
        alpha = storage[start:start + count].reshape(y1 - y0, x1 - x0)
        if not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
            raise ValueError("Invalid normalized local alpha")
        regions.append(dict(region_id=item["region_id"], bbox=(x0, y0, x1, y1), protection_alpha=alpha))
    return regions


def _write(value):
    sys.stdout.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def worker_main():
    # This branch runs only in the explicit CPU vision interpreter.
    import cv2
    from types import SimpleNamespace
    from experiments.evaluation.evaluate_refined import SessionAlgorithms, source_hashes, runtime_metadata
    from experiments.evaluation.evaluate_protection import SceneAdvertisement, normalized_mask
    from experiments.scenes.full_line_scenes import iter_full_line_sequence
    from white_line.observations import LineGeometry
    from white_line.projected_regions import project_regions
    config = json.loads(sys.stdin.readline())
    cv2.setNumThreads(1)
    shape = tuple(config["shape"])
    layout, size = layout_for(shape)
    algorithms = SessionAlgorithms((config["method"],))
    samples = iter(iter_full_line_sequence(config["case"], warmup_frames=config["warmup_frames"],
                   live_frames=config["live_frames"], shape=shape, fps=config["fps"], seed=config["seed"]))
    source = source_hashes()
    ad_scene = SceneAdvertisement()
    current, processed, current_input_hash = None, True, None
    block = shared_memory.SharedMemory(create=True, size=size)
    arrays = {}
    try:
        arrays = shared_arrays(block, layout)
        _write(dict(kind="ready", shared_name=block.name, layout=layout, shared_bytes=size,
                    interpreter=sys.executable, python_version=sys.version, cv2_version=cv2.__version__,
                    source_sha256=source, runtime=runtime_metadata(), driver_sha256=file_hash(__file__)))
        for line in sys.stdin:
            request = json.loads(line)
            command = request["command"]
            if command == "next":
                if not processed:
                    raise ValueError("Previous current frame was never processed")
                if current_input_hash is not None:
                    # Integrity check happens after the prior synchronized
                    # output, outside its measured request/render interval.
                    if digest(current.image) != current_input_hash or digest(arrays["frame"]) != current_input_hash:
                        raise ValueError("CPU segmentation or GPU consumer mutated the current source frame")
                    current_input_hash = None
                try:
                    current = next(samples)
                except StopIteration:
                    if source_hashes() != source:
                        raise RuntimeError("Sources changed during E2E sequence")
                    _write(dict(kind="finished", profiles=algorithms.profiles, source_sha256_at_end=source_hashes()))
                    continue
                started = perf_counter()
                warmup = algorithms.prepare(current)
                prepare_ms = (perf_counter() - started) * 1000.
                if current.phase == "warmup":
                    _write(dict(kind="width_warmup", frame_id=current.frame_id, prepare_ms=prepare_ms))
                    continue
                # Fixed nominal projection only positions the common ad; it is
                # independent of which candidate produced the line protection.
                projected = project_regions(current.image.shape, current.world_to_image,
                                            segments=current.segments_world, physical_line_width=.12)
                regions = [SimpleNamespace(bbox=r.bbox, projected_endpoints=r.endpoints,
                    geometry=None if r.endpoints is None else LineGeometry(*r.endpoints, *r.widths)) for r in projected]
                ad, ad_alpha = ad_scene.render(current, regions)
                arrays["frame"][:] = current.image
                arrays["ad"][:] = ad
                arrays["ad_alpha"][:] = ad_alpha
                arrays["foreground"][:] = normalized_mask(current.occlusion_mask, shape)
                ys, xs = np.nonzero(arrays["foreground"])
                foreground_box = None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                processed = False
                current_input_hash = digest(arrays["frame"])
                _write(dict(kind="frame", frame_id=current.frame_id, timestamp_ms=current.timestamp_ms,
                    force_cut=current.force_cut, foreground_bbox=foreground_box,
                    input_sha256=current_input_hash, ad_sha256=digest(arrays["ad"]),
                    ad_alpha_sha256=digest(arrays["ad_alpha"]), profile_hash=json_hash(algorithms.profiles),
                    prepare_ms_excluded=prepare_ms))
            elif command == "process":
                if current is None or processed or request["frame_id"] != current.frame_id:
                    raise ValueError("Process must consume exactly the current unprocessed frame")
                start = perf_counter()
                result = algorithms.process(config["method"], current)
                cpu_ms = (perf_counter() - start) * 1000.
                pack_start = perf_counter()
                descriptors, offset = [], 0
                for region in result.regions:
                    descriptor = dict(region_id=region.region_id, bbox=region.bbox, status=region.status)
                    if region.bbox is not None:
                        patch = region.protection_alpha
                        x0, y0, x1, y1 = region.bbox
                        if patch.dtype != np.float32 or patch.shape != (y1-y0, x1-x0):
                            raise ValueError("Algorithm did not return float32 local ROI alpha")
                        count = patch.size
                        if offset + count > arrays["roi_storage"].size:
                            raise ValueError("ROI payload exceeds fixed shared buffer capacity")
                        arrays["roi_storage"][offset:offset+count] = patch.reshape(-1)
                        descriptor.update(offset_elements=offset, elements=count, alpha_sha256=digest(patch))
                        offset += count
                    descriptors.append(descriptor)
                processed = True
                _write(dict(kind="segmented", frame_id=current.frame_id, cpu_process_ms=cpu_ms,
                    roi_pack_ms=(perf_counter()-pack_start)*1000., regions=descriptors, roi_payload_bytes=offset*4))
            elif command == "close":
                _write(dict(kind="closed"))
                break
            else:
                raise ValueError("Unknown worker command")
    finally:
        arrays.clear()
        block.close()
        block.unlink()


class Worker:
    """A serial request/response worker; bounded reply queue and shared payload."""
    def __init__(self, interpreter, config, timeout=90.):
        self.timeout, self.closed, self.block = timeout, False, None
        self.process = subprocess.Popen([str(interpreter), "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", bufsize=1, cwd=str(ROOT))
        self.queue = Queue(maxsize=1)
        def reader():
            try:
                for line in self.process.stdout:
                    self.queue.put(line)
            finally:
                self.queue.put(None)
        Thread(target=reader, daemon=True).start()
        try:
            self.send(config)
            self.metadata = self.receive()
            if self.metadata.get("kind") != "ready":
                raise RuntimeError("CPU worker did not initialize")
            self.block = shared_memory.SharedMemory(name=self.metadata["shared_name"])
            self.arrays = shared_arrays(self.block, self.metadata["layout"])
        except BaseException:
            self.close()
            raise

    def send(self, value):
        self.process.stdin.write(json.dumps(value) + "\n")
        self.process.stdin.flush()

    def receive(self):
        line = self.queue.get(timeout=self.timeout)
        if line is None:
            raise RuntimeError("CPU worker exited: " + self.process.stderr.read()[-3000:])
        value = json.loads(line)
        if value.get("kind") == "error":
            raise RuntimeError(value["error"])
        return value

    def request(self, command, **kwargs):
        self.send(dict(command=command, **kwargs))
        return self.receive()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.process.poll() is None:
                try:
                    self.request("close")
                except Exception:
                    pass
            self.process.wait(timeout=5.)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5.)
        finally:
            if hasattr(self, "arrays"):
                self.arrays.clear()
            if self.block is not None:
                self.block.close()
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream:
                    stream.close()


def run_case(config, methods, cpu_python, *, render_warmup=6, ipc_only=False):
    from experiments.evaluation.compositing import composite_reference
    from white_line.protection_compositing import compose_protection_alpha
    workers, renderers, held = {}, {}, {}
    reference_renderer = None
    rows, checks, warmup_rows, endings, profiles = [], [], [], {}, {}
    renderer_sources = runtime_metadata = None
    if not ipc_only:
        import torch
        import virtualads
        from virtualads import RenderOptions
        from scripts.integration.check_protection_renderer import SyntheticIdentityOwner, _data_and_ad
        from white_line.protection_compositing import make_protection_renderer, render_with_protection
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in selected GPU interpreter")
        runtime = Path(virtualads.__file__).resolve().parent
        renderer_sources = {p.relative_to(runtime).as_posix(): file_hash(p) for p in sorted(runtime.rglob("*.py"))}
        runtime_metadata = dict(torch_version=torch.__version__, cuda_version=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(0), torch_cpu_threads=torch.get_num_threads(), numpy_version=np.__version__,
            virtualads_package=str(runtime), driver_python=sys.executable)
    try:
        for method in methods:
            workers[method] = Worker(cpu_python, {**config, "method": method})
            held[method] = deque(maxlen=2)
            if not ipc_only:
                renderers[method] = make_protection_renderer(SyntheticIdentityOwner(), RenderOptions(frame_layout="HWC", ad_layout="HWC", batch_chunk_size=0), device="cuda:0")
        if not ipc_only:
            reference_renderer = make_protection_renderer(SyntheticIdentityOwner(), RenderOptions(frame_layout="HWC", ad_layout="HWC", batch_chunk_size=0), device="cuda:0")
        live_index = 0
        while True:
            prepared = {m: workers[m].request("next") for m in methods}
            kinds = {r["kind"] for r in prepared.values()}
            if len(kinds) != 1:
                raise ValueError("Candidates do not share the same input lifecycle")
            kind = next(iter(kinds))
            if kind == "finished":
                endings = prepared
                break
            if kind == "width_warmup":
                warmup_rows.append(prepared)
                continue
            if kind != "frame":
                raise ValueError("Unexpected CPU worker reply")
            for key in ("frame_id", "timestamp_ms", "input_sha256", "ad_sha256", "ad_alpha_sha256"):
                if len({r[key] for r in prepared.values()}) != 1:
                    raise ValueError("Candidates received different current input/ad: " + key)
            # Timing fields are excluded from a profile equality check below;
            # actual immutable profile values must be identical after replay.
            shift = live_index % len(methods)
            order = methods[shift:] + methods[:shift]
            outputs, actual_regions, foregrounds = {}, {}, {}
            for method in order:
                worker, ready = workers[method], prepared[method]
                for previous, expected_hash in held[method]:
                    if digest(previous) != expected_hash:
                        raise AssertionError("A later frame changed a retained independent NumPy output")
                t0 = perf_counter()
                segmented = worker.request("process", frame_id=ready["frame_id"])
                t1 = perf_counter()
                regions = local_regions(worker.arrays["roi_storage"], segmented["regions"], config["shape"])
                foreground = []
                if ready["foreground_bbox"] is not None:
                    x0,y0,x1,y1 = ready["foreground_bbox"]
                    foreground = [dict(bbox=(x0,y0,x1,y1), mask=worker.arrays["foreground"][y0:y1,x0:x1])]
                if not ipc_only:
                    data, materials = _data_and_ad(worker.arrays["frame"], worker.arrays["ad"], worker.arrays["ad_alpha"])
                    data.update(frame_id=ready["frame_id"], imgs_raw_version=ready["frame_id"])
                    if ready["force_cut"]:
                        renderers[method].reset_history()
                t2 = perf_counter()
                if ipc_only:
                    output = worker.arrays["frame"].copy()
                else:
                    output = render_with_protection(renderers[method], data, worker.arrays["frame"], materials, regions, foreground_items=foreground)
                t3 = perf_counter()
                record = dict(case=config["case"], method=method, live_index=live_index, frame_id=ready["frame_id"],
                    phase="renderer_warmup" if live_index < render_warmup else "measured", force_cut=ready["force_cut"],
                    order=list(order), input_sha256=ready["input_sha256"], output_sha256=digest(output),
                    cpu_process_ms=segmented["cpu_process_ms"], roi_pack_ms=segmented["roi_pack_ms"],
                    cpu_request_roundtrip_ms=(t1-t0)*1000., render_input_prepare_ms=(t2-t1)*1000.,
                    renderer_call_ms=(t3-t2)*1000., direct_end_to_end_ms=(t3-t0)*1000.,
                    region_ids=[r["region_id"] for r in segmented["regions"]],
                    local_region_count=len(regions), roi_payload_bytes=segmented["roi_payload_bytes"],
                    local_bboxes=[r["bbox"] for r in regions],
                    local_alpha_sha256=[r.get("alpha_sha256") for r in segmented["regions"]],
                    foreground_bbox=ready["foreground_bbox"])
                rows.append(record)
                outputs[method], actual_regions[method], foregrounds[method] = output, regions, foreground
                held[method].append((output, digest(output)))
            if not ipc_only and live_index in {0, render_warmup, config["live_frames"]//2, config["live_frames"]-1}:
                # Independent actual-renderer oracle outside every timed path.
                example = workers[methods[0]].arrays
                data, materials = _data_and_ad(example["frame"], example["ad"], example["ad_alpha"])
                data.update(frame_id=live_index, imgs_raw_version=live_index)
                unprotected = reference_renderer.render_img(data, example["frame"], materials)
                for method in methods:
                    items = [dict(bbox=r["bbox"], mask=r["protection_alpha"]) for r in actual_regions[method]] + foregrounds[method]
                    union = compose_protection_alpha(config["shape"], items)
                    expected = composite_reference(example["frame"], unprotected, union)
                    error = np.abs(outputs[method].astype(np.int16) - expected.astype(np.int16))
                    if error.max(initial=0) > 1:
                        raise AssertionError("Live local-ROI result differs from actual-renderer reference")
                    for value, original in ((1., example["frame"]), (0., unprotected)):
                        if not np.array_equal(outputs[method][union == value], original[union == value]):
                            raise AssertionError("Exact alpha endpoint behavior differs")
                    gpu_union = renderers[method].mask_builder.build(items, height=config["shape"][0], width=config["shape"][1], device=torch.device("cuda:0")).detach().cpu().numpy()
                    if not np.array_equal(gpu_union, union):
                        raise AssertionError("Local ROI upload/max union changed alpha")
                    checks.append(dict(method=method, live_index=live_index, max_uint8_error=int(error.max(initial=0)),
                                       gpu_local_union_exact=True, endpoint_pixels_exact=True))
            live_index += 1
        for method, ending in endings.items():
            profiles[method] = {k: v["profile"] for k,v in ending["profiles"].items()}
            if ending["source_sha256_at_end"] != workers[method].metadata["source_sha256"]:
                raise ValueError("E2E worker sources changed")
        if len({json_hash(p) for p in profiles.values()}) != 1:
            raise ValueError("Candidates used different immutable width profiles")
        if not ipc_only and renderer_sources != {p.relative_to(runtime).as_posix(): file_hash(p) for p in sorted(runtime.rglob("*.py"))}:
            raise ValueError("GPU renderer source changed during E2E sequence")
        metadata = {m: workers[m].metadata for m in methods}
    finally:
        # Release every independent worker/renderer even if one close or an
        # ownership check fails. Do not mask the original processing failure.
        active_error = sys.exc_info()[0] is not None
        cleanup_errors = []
        for renderer in [*renderers.values(), reference_renderer]:
            if renderer is not None:
                try:
                    renderer.close()
                except Exception as error:
                    cleanup_errors.append(error)
        for method in held:
            for value, expected_hash in held[method]:
                if digest(value) != expected_hash:
                    cleanup_errors.append(AssertionError("Renderer close changed a held independent output"))
        for worker in workers.values():
            try:
                worker.close()
            except Exception as error:
                cleanup_errors.append(error)
        if cleanup_errors and not active_error:
            raise cleanup_errors[0]
    return dict(case=config["case"], config=config, methods=list(methods), rows=rows, correctness_checks=checks,
        width_warmup=warmup_rows, width_profiles=profiles, workers=metadata, renderer_source_sha256=renderer_sources,
        runtime=runtime_metadata,
        summary={m: {key: stats([r[key] for r in rows if r["method"] == m and r["phase"] == "measured"])
                     for key in ("cpu_process_ms", "roi_pack_ms", "cpu_request_roundtrip_ms", "render_input_prepare_ms", "renderer_call_ms", "direct_end_to_end_ms")}
                 for m in methods})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ipc-only", action="store_true", help="CPU-only transport/lifecycle smoke; never reported as CUDA E2E")
    parser.add_argument("--cpu-python", type=Path, default=Path(os.environ.get("WHITE_LINE_CPU_PYTHON", str(ROOT.parent / "env/court_detector/Scripts/python.exe"))))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--methods", nargs="+", default=["protection_v1", "full_line_v1", "profile_adaptive"])
    parser.add_argument("--cases", nargs="+", default=["parent_rescue", "projection_jitter", "zoom_cut_occlusion"])
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--live-frames", type=int, default=30)
    parser.add_argument("--renderer-warmup", type=int, default=6)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261027)
    args = parser.parse_args(argv)
    if args.worker:
        try:
            worker_main()
        except Exception as error:
            _write(dict(kind="error", error=str(error), error_type=type(error).__name__))
            traceback.print_exc(file=sys.stderr)
            return 1
        return 0
    if args.output is None or args.output.exists():
        parser.error("--output must be a new JSON file")
    if args.renderer_warmup < 0 or args.live_frames <= args.renderer_warmup:
        parser.error("Live frames must exceed renderer warmup count")
    gpu_python = Path(os.environ.get("PASTE_GPU_PYTHON", str(ROOT.parent / "env/paste_gpu_performance/Scripts/python.exe")))
    if not args.ipc_only and Path(sys.executable).resolve() != gpu_python.resolve():
        return subprocess.call([str(gpu_python), str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
    reports = []
    start_hash = file_hash(__file__)
    for case in args.cases:
        config = dict(case=case, shape=[args.height,args.width], warmup_frames=args.warmup_frames,
                      live_frames=args.live_frames, fps=args.fps, seed=args.seed)
        reports.append(run_case(config, tuple(args.methods), args.cpu_python, render_warmup=args.renderer_warmup, ipc_only=args.ipc_only))
        print(json.dumps({"case": case, "summary": reports[-1]["summary"]}, indent=2), flush=True)
    if file_hash(__file__) != start_hash:
        raise RuntimeError("E2E driver changed during measurement")
    report = dict(schema="refined-live-e2e-v1", mode="cpu_ipc_smoke_no_gpu" if args.ipc_only else "cpu_worker_to_real_cuda_renderer",
        driver_python=sys.executable, cpu_python=str(args.cpu_python.resolve()), script_sha256=start_hash, cases=reports,
        notes=["Fresh persistent CPU workers and independent renderers per case/method; methods execute serially with per-frame rotating order.",
               "Direct end-to-end clock includes CPU request/response IPC, segmentation, local ROI packing, live render input preparation, local ROI upload and synchronized independent NumPy result. No offline alpha is loaded.",
               "Input generation/decoding, width warmup/profile freeze and first renderer warmup frames are excluded. Encoding/network/production camera/blur callbacks are not measured.",
               "SyntheticIdentityOwner is an explicit acceptance fixture; the actual public ImageRenderer is used with prepared advertisement pixels and radius=0 for already-feathered alpha.",
               "Masks are the actual three ROI-local outputs, with absent offscreen targets retained in metadata. Foreground uses its separate tight bounding box. No full-frame line-alpha replacement is uploaded.",
               "Shared storage and reply queues are bounded; next frame cannot overwrite input/ROI payload before current synchronous output is consumed. Output ownership is checked across later frames and close.",
               "Stage distributions are descriptive and are not added to estimate E2E; direct_end_to_end_ms is measured directly. Correctness checks are outside timed calls on explicitly listed frames."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
