"""Measured ordered CPU/GPU overlap on a finite predecoded 1080p fixture.

One CPU worker owns one sequential segmenter and immutable fixture cache. Its
single shared scratch block is copied into owned packets before publication.
The GPU caller owns one synchronous renderer. Two leases bound prepare+render
packets; a one-element ready queue provides backpressure without frame drops.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from multiprocessing import shared_memory
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter, sleep
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.integration.check_refined_e2e import digest, file_hash, shared_arrays, local_regions, stats, _write
from scripts.integration.check_realtime_renderer import (execution_hashes, jsonable, static_artwork,
    static_parameters, TimedRenderer)
from white_line.ordered_pipeline import OrderedPipeline


def scratch_layout(shape):
    h, w = map(int, shape)
    offset, layout = 0, {}
    for name, dimensions, dtype in (("frame", (h, w, 3), np.uint8),
            ("foreground", (h, w), np.uint8), ("roi_storage", (3*h*w,), np.float32)):
        offset = (offset + 63) // 64 * 64
        size = int(np.prod(dimensions)) * np.dtype(dtype).itemsize
        layout[name] = dict(shape=list(dimensions), dtype=np.dtype(dtype).str, offset=offset, nbytes=size)
        offset += size
    return layout, offset


def worker_main():
    import cv2
    from types import SimpleNamespace
    from experiments.evaluation.evaluate_refined import SessionAlgorithms, factory, runtime_metadata
    from experiments.evaluation.evaluate_full_line import algorithm_call
    from experiments.scenes.full_line_scenes import iter_full_line_sequence
    config = json.loads(sys.stdin.readline())
    cv2.setNumThreads(1)
    sources = execution_hashes()
    initialization = perf_counter()
    initial = SessionAlgorithms(("lsd_ema",))
    cache, frame_metadata = [], []
    # Build the finite test source outside all live clocks. Production callers
    # supply decoded frames; this cache is not an input queue in OrderedPipeline.
    for raw in iter_full_line_sequence(config["case"], warmup_frames=config["warmup_frames"],
            live_frames=config["live_frames"], shape=tuple(config["shape"]), fps=30., seed=config["seed"]):
        sample = SimpleNamespace(image=raw.image, scene_id=raw.scene_id, frame_id=raw.frame_id,
            timestamp_ms=raw.timestamp_ms, phase=raw.phase, world_to_image=raw.world_to_image,
            parent_segments_world=raw.parent_segments_world, segments_world=raw.segments_world,
            motion_h=None, force_cut=raw.force_cut, occlusion_mask=raw.occlusion_mask,
            priors={}, parent_priors={}, metadata={key: raw.metadata[key] for key in
                ("kind", "width_session_id", "case", "phase")})
        initial.prepare(sample)
        if raw.phase != "live":
            continue
        sample.image.setflags(write=False)
        sample.occlusion_mask.setflags(write=False)
        ys, xs = np.nonzero(sample.occlusion_mask)
        bbox = None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1]
        frame_metadata.append(dict(frame_id=sample.frame_id, timestamp_ms=sample.timestamp_ms,
            force_cut=sample.force_cut, input_sha256=digest(sample.image), foreground_bbox=bbox,
            world_to_image=sample.world_to_image.tolist(), segments_world=sample.segments_world.tolist()))
        cache.append(sample)
    del raw
    if not cache:
        raise ValueError("Empty live fixture")
    profile = deepcopy(initial.profiles[cache[0].scene_id]["profile"])
    profiles = deepcopy(initial.profiles)
    del initial
    layout, size = scratch_layout(config["shape"])
    block = shared_memory.SharedMemory(create=True, size=size)
    arrays, pipeline, next_index, method = {}, None, 0, None
    try:
        arrays = shared_arrays(block, layout)
        cache_bytes = sum(s.image.nbytes + s.occlusion_mask.nbytes + s.world_to_image.nbytes +
                          s.parent_segments_world.nbytes + s.segments_world.nbytes for s in cache)
        _write(dict(kind="ready", pid=os.getpid(), shared_name=block.name, layout=layout,
            shared_bytes=size, input_cache_bytes=cache_bytes, cache_frames=len(cache),
            initialization_ms=(perf_counter()-initialization)*1000., profiles=profiles,
            runtime=runtime_metadata(), source_sha256=sources, frame_metadata=frame_metadata))
        for line in sys.stdin:
            request = json.loads(line)
            command = request["command"]
            if command == "reset":
                method = request["method"]
                if method not in ("lsd_ema", "profile_ema"):
                    raise ValueError("Unsupported observer")
                pipeline = factory(method, session_id=cache[0].scene_id, units="metres", width_profile=deepcopy(profile))
                if json.dumps(pipeline.width_profile, sort_keys=True) != json.dumps(profile, sort_keys=True):
                    raise ValueError("Reset changed frozen width profile")
                next_index = 0
                _write(dict(kind="reset", method=method, profile=profile))
            elif command == "process":
                index = request["index"]
                if pipeline is None or index != next_index or not 0 <= index < len(cache):
                    raise ValueError("CPU processing must consume each fixture frame exactly once in order")
                sample = cache[index]
                start = perf_counter()
                result = algorithm_call(pipeline, method, sample)
                cpu_ms = (perf_counter()-start)*1000.
                start = perf_counter()
                arrays["frame"][:] = sample.image
                arrays["foreground"][:] = sample.occlusion_mask
                descriptors, offset = [], 0
                for region in result.regions:
                    item = dict(region_id=region.region_id, bbox=region.bbox, status=region.status)
                    if region.bbox is not None:
                        alpha = region.protection_alpha
                        if alpha.dtype != np.float32 or offset + alpha.size > arrays["roi_storage"].size:
                            raise ValueError("Invalid or oversized local ROI payload")
                        arrays["roi_storage"][offset:offset+alpha.size] = alpha.reshape(-1)
                        item.update(offset_elements=offset, elements=alpha.size, alpha_sha256=digest(alpha))
                        offset += alpha.size
                    descriptors.append(item)
                next_index += 1
                _write(dict(kind="segmented", index=index, ready=frame_metadata[index], regions=descriptors,
                    cpu_process_ms=cpu_ms, shared_pack_ms=(perf_counter()-start)*1000.,
                    roi_payload_bytes=offset*4, motion=jsonable(result.diagnostics.get("protection_motion"))))
            elif command == "verify":
                intact = all(digest(s.image) == m["input_sha256"] for s, m in zip(cache, frame_metadata))
                current_sources = execution_hashes()
                if not intact or current_sources != sources:
                    raise ValueError("Input fixture or source changed during execution")
                _write(dict(kind="verified", input_ownership=True, consumed_frames=next_index,
                            source_sha256_at_end=current_sources))
            elif command == "close":
                _write(dict(kind="closed"))
                break
            else:
                raise ValueError("Unknown worker command")
    finally:
        arrays.clear()
        block.close()
        block.unlink()


def terminate_owned_process_tree(process):
    """Terminate only this Popen tree, including Windows venv launchers' child."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        process.terminate()


class FixtureWorker:
    def __init__(self, interpreter, config):
        self.closed, self.block, self.arrays = False, None, {}
        self.prepare_idle = Event()
        self.prepare_idle.set()
        self.process = subprocess.Popen([str(interpreter), "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.queue = Queue(maxsize=2)

        def read():
            try:
                for line in self.process.stdout:
                    self.queue.put(line)
            finally:
                self.queue.put(None)
        self.reader = Thread(target=read, daemon=True)
        self.reader.start()
        try:
            self.send(config)
            self.metadata = self.receive()
            if self.metadata.get("kind") != "ready":
                raise ValueError("CPU fixture worker did not initialize")
            self.block = shared_memory.SharedMemory(name=self.metadata["shared_name"])
            self.arrays = shared_arrays(self.block, self.metadata["layout"])
        except BaseException:
            self.abort()
            self.close()
            raise

    def send(self, value):
        self.process.stdin.write(json.dumps(value)+"\n")
        self.process.stdin.flush()

    def receive(self):
        line = self.queue.get(timeout=120.)
        if line is None:
            raise RuntimeError("CPU worker ended before replying")
        result = json.loads(line)
        if result.get("kind") == "error":
            raise RuntimeError(result["error"])
        return result

    def request(self, command, **kwargs):
        self.send(dict(command=command, **kwargs))
        return self.receive()

    def abort(self):
        # Do not clear arrays/close shared memory here: prepare may be copying.
        terminate_owned_process_tree(self.process)

    def close(self):
        if self.closed:
            return
        if not self.prepare_idle.is_set():
            self.abort()
            if not self.prepare_idle.wait(10.):
                # Keeping the mapping alive is safer than invalidating a NumPy
                # copy still reading it. The caller must stop this failed run.
                raise TimeoutError("Cannot close shared storage before prepare has stopped")
        self.closed = True
        try:
            if self.process.poll() is None:
                try:
                    self.request("close")
                except BaseException:
                    self.abort()
            try:
                self.process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                self.abort()
                self.process.wait(timeout=5.)
        finally:
            # Caller guarantees producer join before close, unlike abort.
            self.arrays.clear()
            if self.block is not None:
                self.block.close()
            while not self.queue.empty():
                self.queue.get_nowait()
            self.reader.join(timeout=2.)
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                stream.close()


def summarize_trace(trace):
    rows = trace["rows"]
    ends = np.asarray([r["render_end_s"] for r in rows], np.float64)
    intervals = np.diff(ends)*1000.
    count = len(rows)
    steady = (count-1)/(ends[-1]-ends[0]) if count > 1 and ends[-1] > ends[0] else None
    latency = [r["arrival_to_output_ms"] for r in rows]
    quarter = max(1, count//4)
    overlap = sum(max(0., min(p["prepare_end_s"], r["render_end_s"]) -
        max(p["prepare_start_s"], r["render_start_s"])) for p in rows for r in rows)*1000.
    return dict(frames=count, steady_output_fps=steady,
        completion_fps_including_fill=count/ends[-1] if count and ends[-1] else None,
        wall_fps_including_fill_and_drain=count/trace["duration_s"] if trace["duration_s"] else None,
        output_interval_ms=stats(intervals), arrival_to_output_ms=stats(latency),
        final_latency_ms=latency[-1] if latency else None,
        last_quarter_minus_first_quarter_latency_ms=float(np.mean(latency[-quarter:])-np.mean(latency[:quarter])) if latency else None,
        admission_delay_ms=stats([r["admission_delay_ms"] for r in rows]),
        ready_wait_ms=stats([r["ready_wait_ms"] for r in rows]),
        capacity_wait_ms=stats([r["capacity_wait_ms"] for r in rows]),
        prepare_ms=stats([r["prepare_ms"] for r in rows]), render_ms=stats([r["render_ms"] for r in rows]),
        cpu_process_ms=stats([r["cpu_process_ms"] for r in rows]),
        renderer_call_ms=stats([r["renderer_call_ms"] for r in rows]),
        measured_cpu_gpu_interval_overlap_ms=overlap,
        counters=trace["counters"], target_fps=trace["target_fps"])


def run_mode(worker, config, method, mode, *, renderer_warmup=6, ipc_only=False):
    from white_line.render_inputs import StaticProjectedAdvertisement
    renderer, adapter = None, None
    outputs, metadata, retained_outputs = [], [], []
    reset = worker.request("reset", method=method)
    if not ipc_only:
        from virtualads import RenderOptions
        from white_line.protection_compositing import make_protection_renderer
        from scripts.integration.check_protection_renderer import SyntheticIdentityOwner
        renderer = make_protection_renderer(SyntheticIdentityOwner(),
            RenderOptions(frame_layout="HWC", ad_layout="HWC", batch_chunk_size=0), device="cuda:0")
        proxy = TimedRenderer(renderer)
        adapter = StaticProjectedAdvertisement(static_artwork(), content_version="pipeline-static-1")

    def prepare_owned(index):
        response = worker.request("process", index=index)
        if response.get("kind") != "segmented" or response["index"] != index:
            raise ValueError("CPU reply sequence mismatch")
        start = perf_counter()
        frame = worker.arrays["frame"].copy()
        regions = [dict(r, protection_alpha=r["protection_alpha"].copy()) for r in
                   local_regions(worker.arrays["roi_storage"], response["regions"], config["shape"])]
        foreground = []
        bbox = response["ready"]["foreground_bbox"]
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            foreground = [dict(bbox=tuple(bbox), mask=worker.arrays["foreground"][y0:y1,x0:x1].astype(np.float32)/255.)]
        ready = deepcopy(response["ready"])
        own_bytes = frame.nbytes + sum(r["protection_alpha"].nbytes for r in regions) + sum(f["mask"].nbytes for f in foreground)
        return dict(index=index, frame=frame, regions=regions, foreground=foreground, ready=ready,
            measurements=dict(cpu_process_ms=response["cpu_process_ms"], shared_pack_ms=response["shared_pack_ms"],
                owned_copy_ms=(perf_counter()-start)*1000., owned_packet_bytes=own_bytes,
                frame_id=ready["frame_id"], input_sha256=ready["input_sha256"],
                local_alpha_sha256=[r.get("alpha_sha256") for r in response["regions"]], motion=response["motion"]))

    def prepare(index):
        worker.prepare_idle.clear()
        try:
            return prepare_owned(index)
        finally:
            worker.prepare_idle.set()

    def render(packet):
        if ipc_only:
            output = packet["frame"].copy()
            render_ms = 0.
        else:
            if packet["ready"]["force_cut"]:
                renderer.reset_history()
            data = static_parameters(packet["ready"], config["shape"])
            output = adapter.render(proxy, data, packet["frame"], packet["regions"], foreground_items=packet["foreground"])
            render_ms = proxy.last_ms
        if output.dtype != np.uint8 or output.shape != packet["frame"].shape or np.shares_memory(output, packet["frame"]):
            raise ValueError("Renderer output is not independently owned")
        return dict(output=output, measurements={**packet["measurements"], "renderer_call_ms":render_ms})

    def consume(index, result, row):
        # Verification is delayed until after the stream. This finite acceptance
        # sink retains owned references, not an internal pipeline output queue.
        retained_outputs.append(result["output"])
        row.update(result["measurements"])

    trace = None
    warmup_rows = []
    try:
        for index in range(renderer_warmup):
            start = perf_counter()
            result = render(prepare(index))
            row = dict(sequence=index, warmup_ms=(perf_counter()-start)*1000.)
            consume(index, result, row)
            warmup_rows.append(row)
        indices = range(renderer_warmup, config["live_frames"])
        if mode == "serial":
            rows, start = [], perf_counter()
            for sequence, index in enumerate(indices):
                arrival = perf_counter()-start
                before = perf_counter()-start
                packet = prepare(index)
                after = perf_counter()-start
                render_start = perf_counter()-start
                result = render(packet)
                finish = perf_counter()-start
                row = dict(sequence=sequence, arrival_s=arrival, admitted_s=before,
                    admission_delay_ms=(before-arrival)*1000., capacity_wait_ms=0.,
                    prepare_start_s=before, prepare_end_s=after, prepare_ms=(after-before)*1000.,
                    render_start_s=render_start, render_end_s=finish, render_ms=(finish-render_start)*1000.,
                    ready_wait_ms=(render_start-after)*1000., arrival_to_output_ms=(finish-arrival)*1000.)
                consume(sequence, result, row)
                rows.append(row)
                del packet
            trace = dict(rows=rows, duration_s=perf_counter()-start, target_fps=None, completed=True,
                producer_joined=True, counters=dict(max_in_flight=1,max_ready=0,in_flight=0,
                    prepared=len(rows),rendered=len(rows),discarded=0,abort_called=False))
        else:
            pipeline = OrderedPipeline(prepare, render, on_abort=worker.abort,
                join_timeout=10., trace_limit=config["live_frames"])
            trace = pipeline.run(indices, fps=30. if mode=="paced30" else None, on_output=consume)
        if not trace["completed"] or not trace["producer_joined"] or len(retained_outputs)!=config["live_frames"]:
            raise ValueError("Pipeline did not consume every frame and join")
        verified = worker.request("verify")
        if verified["consumed_frames"] != config["live_frames"]:
            raise ValueError("CPU worker skipped a frame")
        for i, output in enumerate(retained_outputs):
            if any(np.shares_memory(output, previous) for previous in retained_outputs[:i]):
                raise ValueError("Outputs share reusable storage across frames")
            outputs.append(digest(output))
        metadata = warmup_rows + trace["rows"]
        if [r["frame_id"] for r in metadata] != [r["frame_id"] for r in worker.metadata["frame_metadata"]]:
            raise ValueError("Output order differs from source frame order")
        summary = summarize_trace(trace)
        summary.update(verification_sink_bytes=sum(x.nbytes for x in retained_outputs),
                       max_owned_packet_bytes=max(r["owned_packet_bytes"] for r in metadata),
                       output_ownership_verified=True, input_ownership_verified=verified["input_ownership"])
        result = dict(method=method, mode=mode, summary=summary, renderer_warmup_rows=warmup_rows,
            trace=trace, output_sha256=outputs, frozen_profile=reset["profile"],
            source_sha256_at_end=verified["source_sha256_at_end"])
    finally:
        if renderer is not None:
            renderer.close()
    if outputs and [digest(x) for x in retained_outputs] != outputs:
        raise ValueError("Renderer close mutated independently owned outputs")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-python", type=Path, default=ROOT.parent/'env/court_detector/Scripts/python.exe')
    parser.add_argument("--cases", nargs="+", choices=("projection_jitter","zoom_cut_occlusion"), default=["projection_jitter","zoom_cut_occlusion"])
    parser.add_argument("--methods", nargs="+", choices=("lsd_ema","profile_ema"), default=["lsd_ema","profile_ema"])
    parser.add_argument("--live-frames", type=int, default=60)
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--renderer-warmup", type=int, default=6)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--ipc-only", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        try:
            worker_main()
        except BaseException:
            _write(dict(kind="error",error=traceback.format_exc()))
            raise
        return
    if args.output is None or not 0 <= args.renderer_warmup < args.live_frames:
        parser.error("output required; live frames must exceed nonnegative renderer warmup")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Refusing to overwrite pipeline evidence")
    args.output.mkdir(parents=True,exist_ok=True)
    source_start = execution_hashes()
    runtime, renderer_sources = dict(python=sys.executable,numpy=np.__version__), None
    if not args.ipc_only:
        import torch, virtualads
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable: use PASTE_GPU_PYTHON, without modifying either environment")
        renderer_root = Path(virtualads.__file__).resolve().parent
        renderer_sources = {p.relative_to(renderer_root).as_posix():file_hash(p) for p in renderer_root.rglob('*.py')}
        runtime.update(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),renderer_package=str(renderer_root))
    report = dict(schema="ordered-cpu-gpu-pipeline-v1",runtime=runtime,settings=jsonable(vars(args)),
        execution_source_sha256=source_start,renderer_source_sha256=renderer_sources,cases={},
        notes=["Finite predecoded synthetic input cache and frozen-width/renderer warmups are outside live clocks. Source cache bytes and validation sink bytes are explicit; neither is an internal queue.",
        "Exactly one ordered CPU segmenter and one synchronous GPU renderer; two packet leases, at most one READY packet, plus one worker shared scratch area. Prepare copies frame/local alpha/foreground before publication.",
        "Every measured CPU call estimates background LK/RANSAC motion. Supplied synthetic motion is not passed to the segmenter.",
        "Serial, maximum-throughput unpaced and fixed-deadline paced30 modes use identical full input sequences/frozen profiles and fresh tracking/renderer states. Every full-frame NumPy output hash is compared with serial after the timed stream.",
        "Paced arrival is start+index/30 and never slides with backpressure. All source frames are consumed in order. Report measured steady output FPS, fill/drain rates, latency drift, queue/lease peaks and actual prepare/render interval intersections; no theoretical max(stage) speedup.",
        "The external verification sink retains at most the finite fixture frame count, with only reference append during timing. Pixel hashes and ownership checks run afterwards. Production consumers need not retain these outputs.",
        "This fixture excludes camera decode/encode/network and uses static projected artwork with a synthetic identity renderer owner. It is not an actual sustained live-broadcast certification."])
    for case in args.cases:
        config=dict(case=case,shape=[args.height,args.width],warmup_frames=args.warmup_frames,
                    live_frames=args.live_frames,seed=args.seed)
        worker=FixtureWorker(args.cpu_python,config)
        entry=dict(worker=worker.metadata,runs=[])
        try:
            for method in args.methods:
                oracle=None
                for mode in ('serial','unpaced','paced30'):
                    value=run_mode(worker,config,method,mode,renderer_warmup=args.renderer_warmup,ipc_only=args.ipc_only)
                    if oracle is None:
                        oracle=value
                    else:
                        if value['output_sha256']!=oracle['output_sha256'] or value['frozen_profile']!=oracle['frozen_profile']:
                            raise ValueError('Pipeline output/profile differs from serial oracle')
                        before=oracle['renderer_warmup_rows']+oracle['trace']['rows']
                        after=value['renderer_warmup_rows']+value['trace']['rows']
                        if [(r['input_sha256'],r['local_alpha_sha256']) for r in before] != [(r['input_sha256'],r['local_alpha_sha256']) for r in after]:
                            raise ValueError('Input/local alpha differs from serial oracle')
                    value['serial_oracle_exact']=True
                    entry['runs'].append(value)
                    print(json.dumps(dict(case=case,method=method,mode=mode,summary=value['summary'])),flush=True)
        finally:
            worker.close()
        report['cases'][case]=entry
        if execution_hashes()!=source_start:
            raise ValueError('Execution source changed during pipeline measurement')
        (args.output/(case+'.json')).write_text(json.dumps(jsonable(entry),indent=2)+'\n',encoding='utf8',newline='\n')
    if renderer_sources is not None and renderer_sources!={p.relative_to(renderer_root).as_posix():file_hash(p) for p in renderer_root.rglob('*.py')}:
        raise ValueError('Renderer source changed during pipeline measurement')
    report['execution_source_sha256_at_end']=execution_hashes()
    report['status']='passed'
    (args.output/'report.json').write_text(json.dumps(jsonable(report),indent=2)+'\n',encoding='utf8',newline='\n')
    return report


if __name__=='__main__':
    main()
