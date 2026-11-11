"""Live CPU segmentation to synchronous CUDA output, with explicit ad workloads.

prepared_legacy and prepared_workspace consume identical prewarped full-frame
advertisements and must return identical pixels. static_projected uses fixed
small artwork with current projected ROIs; this is a separately labelled
business-shaped workload, not a pixel-equivalent speedup of the first fixture.
The CPU interpreter generates inputs and performs actual current segmentation.
The GPU interpreter needs NumPy/Torch/VirtualAds, not OpenCV.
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

from scripts.integration.check_refined_e2e import (digest, file_hash, json_hash, layout_for,
                                     local_regions, shared_arrays, stats, _write)
from white_line.render_inputs import (PreparedFrameAdvertisement, StaticProjectedAdvertisement,
                                      identity_fixture_camera, project_ad_parameters)

WORKLOADS = ("baseline_prepared_legacy", "prepared_legacy", "prepared_workspace", "static_projected")
METHODS = ("lsd_ema", "profile_ema")


def execution_hashes():
    paths = [path for folder in ("white_line", "experiments", "examples", "scripts")
             for path in (ROOT / folder).rglob("*.py")]
    paths += list((ROOT / "white_line/baselines").rglob("*.json")) + list((ROOT / "configs").rglob("*.json"))
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(set(paths))}


def jsonable(value):
    if isinstance(value, dict):
        # Renderer cache summaries contain dimension-tuples as mapping keys.
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def worker_main():
    import cv2
    from dataclasses import replace
    from types import SimpleNamespace
    from experiments.evaluation.evaluate_refined import SessionAlgorithms, runtime_metadata
    from experiments.evaluation.evaluate_protection import SceneAdvertisement, normalized_mask
    from experiments.scenes.full_line_scenes import iter_full_line_sequence
    from white_line.observations import LineGeometry
    from white_line.projected_regions import project_regions

    config = json.loads(sys.stdin.readline())
    cv2.setNumThreads(1)
    shape = tuple(config["shape"])
    layout, size = layout_for(shape)
    baseline = None
    if config["workload"] == "baseline_prepared_legacy":
        from scripts.benchmarks.benchmark_realtime import (verify_snapshot, load_snapshot_package,
            loaded_package_sources, snapshot_evaluation_factory)
        manifest = verify_snapshot(config["snapshot"], config["snapshot_manifest"])
        package = load_snapshot_package(config["snapshot"])
        old_factory = snapshot_evaluation_factory(package)
        algorithms = SessionAlgorithms((config["method"],), pipeline_factory=old_factory)
        baseline = dict(commit=manifest["repository_commit"], snapshot_manifest_sha256=file_hash(config["snapshot_manifest"]),
                        snapshot=str(config["snapshot"]), package_alias=package.__name__)
    else:
        algorithms = SessionAlgorithms((config["method"],))
    samples = iter(iter_full_line_sequence(config["case"], warmup_frames=config["warmup_frames"],
                   live_frames=config["live_frames"], shape=shape, fps=config["fps"], seed=config["seed"]))
    sources = execution_hashes()
    ad_scene = SceneAdvertisement() if config["workload"] != "static_projected" else None
    current, algorithm_current, processed, input_hash = None, None, True, None
    block = shared_memory.SharedMemory(create=True, size=size)
    arrays = {}
    try:
        arrays = shared_arrays(block, layout)
        _write(dict(kind="ready", shared_name=block.name, layout=layout, shared_bytes=size,
                    interpreter=sys.executable, source_sha256=sources, runtime=runtime_metadata(), baseline=baseline))
        for line in sys.stdin:
            request = json.loads(line)
            command = request["command"]
            if command == "next":
                if not processed:
                    raise ValueError("previous live frame has not been consumed")
                if input_hash is not None:
                    if digest(current.image) != input_hash or digest(arrays["frame"]) != input_hash:
                        raise ValueError("a consumer modified current source pixels")
                    input_hash = None
                try:
                    current = next(samples)
                except StopIteration:
                    final_sources = execution_hashes()
                    if final_sources != sources:
                        raise RuntimeError("execution sources changed during live measurement")
                    loaded_baseline = None
                    if baseline is not None:
                        verify_snapshot(config["snapshot"], config["snapshot_manifest"])
                        if file_hash(config["snapshot_manifest"]) != baseline["snapshot_manifest_sha256"]:
                            raise RuntimeError("baseline source manifest changed")
                        loaded_baseline = loaded_package_sources(package.__name__, config["snapshot"])
                    _write(dict(kind="finished", profiles=algorithms.profiles, source_sha256=final_sources,
                                baseline_loaded_modules=loaded_baseline))
                    continue
                start = perf_counter()
                # Keep true generated motion for fixture advertisement pixels,
                # but independently force the segmenter to estimate its own
                # background LK/RANSAC motion in the measured production-like
                # mode. Both baseline and current see identical image inputs.
                algorithm_current = replace(current, motion_h=None) if config["motion_mode"] == "estimated" else current
                algorithms.prepare(algorithm_current)
                preparation_ms = (perf_counter() - start) * 1000.
                if current.phase == "warmup":
                    _write(dict(kind="width_warmup", frame_id=current.frame_id, preparation_ms=preparation_ms))
                    continue
                ad_generation_ms = 0.
                ad_hash = alpha_hash = None
                if ad_scene is not None:
                    start = perf_counter()
                    projected = project_regions(shape, current.world_to_image,
                                                segments=current.segments_world, physical_line_width=.12)
                    regions = [SimpleNamespace(bbox=r.bbox, projected_endpoints=r.endpoints,
                        geometry=None if r.endpoints is None else LineGeometry(*r.endpoints, *r.widths)) for r in projected]
                    ad, alpha = ad_scene.render(current, regions)
                    arrays["ad"][:] = ad
                    arrays["ad_alpha"][:] = alpha
                    ad_generation_ms = (perf_counter() - start) * 1000.
                    ad_hash, alpha_hash = digest(arrays["ad"]), digest(arrays["ad_alpha"])
                arrays["frame"][:] = current.image
                arrays["foreground"][:] = normalized_mask(current.occlusion_mask, shape)
                ys, xs = np.nonzero(arrays["foreground"])
                bbox = None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                input_hash = digest(arrays["frame"])
                processed = False
                _write(dict(kind="frame", frame_id=current.frame_id, timestamp_ms=current.timestamp_ms,
                    force_cut=current.force_cut, foreground_bbox=bbox, input_sha256=input_hash,
                    ad_sha256=ad_hash, ad_alpha_sha256=alpha_hash,
                    world_to_image=np.asarray(current.world_to_image).tolist(),
                    segments_world=np.asarray(current.segments_world).tolist(),
                    preparation_ms_excluded=preparation_ms,
                    prepared_ad_generation_ms_excluded=ad_generation_ms))
            elif command == "process":
                if current is None or processed or request["frame_id"] != current.frame_id:
                    raise ValueError("process must consume exactly the current unprocessed frame")
                start = perf_counter()
                result = algorithms.process(config["method"], algorithm_current)
                cpu_ms = (perf_counter() - start) * 1000.
                start = perf_counter()
                descriptors, offset = [], 0
                for region in result.regions:
                    item = dict(region_id=region.region_id, bbox=region.bbox, status=region.status)
                    if region.bbox is not None:
                        patch = region.protection_alpha
                        x0, y0, x1, y1 = region.bbox
                        if patch.dtype != np.float32 or patch.shape != (y1 - y0, x1 - x0):
                            raise ValueError("segmentation did not return local float32 ROI alpha")
                        count = patch.size
                        if offset + count > arrays["roi_storage"].size:
                            raise ValueError("ROI payload exceeds its bounded shared buffer")
                        arrays["roi_storage"][offset:offset + count] = patch.reshape(-1)
                        item.update(offset_elements=offset, elements=count, alpha_sha256=digest(patch))
                        offset += count
                    descriptors.append(item)
                processed = True
                _write(dict(kind="segmented", cpu_process_ms=cpu_ms, roi_pack_ms=(perf_counter() - start) * 1000.,
                            regions=descriptors, roi_payload_bytes=offset * 4,
                            motion=jsonable(result.diagnostics.get("protection_motion"))))
            elif command == "close":
                _write(dict(kind="closed"))
                break
            else:
                raise ValueError("unknown CPU worker request")
    finally:
        arrays.clear()
        block.close()
        block.unlink()


class Worker:
    """Bounded synchronous bridge; no in-flight frame is overwritten."""
    def __init__(self, interpreter, config):
        self.closed, self.block, self.arrays = False, None, {}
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
        line = self.queue.get(timeout=120.)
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
            self.arrays.clear()
            if self.block is not None:
                self.block.close()
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                stream.close()


def static_artwork():
    """Small deterministic owned source, created once outside the live timer."""
    h, w = 128, 256
    yy, xx = np.indices((h, w))
    check = ((xx // 24 + yy // 16) % 2).astype(bool)
    source = np.empty((h, w, 4), np.float32)
    source[check, :3], source[~check, :3] = (185, 40, 180), (30, 170, 240)
    source[..., 3] = np.float32(.85) * np.float32(255.)
    return {(target, 1): source.copy() for target in ("center", "left", "right")}


def static_parameters(ready, shape, source_hw=(128, 256)):
    """Current projection is built inside the live measured interval."""
    parameters = []
    source_h, source_w = source_hw
    segments = np.asarray(ready["segments_world"], np.float64)[..., :2]
    for target, ends in zip(("center", "left", "right"), segments):
        vector = ends[1] - ends[0]
        length = float(np.linalg.norm(vector))
        direction = vector / length
        normal = np.array([-direction[1], direction[0]])
        # Fixed finite advertisement extends 1 chart/metre unit beyond either
        # child endpoint and 2 units to either side. It never grows with masks.
        origin = ends[0] - direction - 2. * normal
        material_to_world = np.array([[4. * normal[0] / (source_w - 1), (length + 2.) * direction[0] / (source_h - 1), origin[0]],
                                     [4. * normal[1] / (source_w - 1), (length + 2.) * direction[1] / (source_h - 1), origin[1]],
                                     [0., 0., 1.]])
        item = project_ad_parameters(shape, ready["world_to_image"], material_to_world, source_hw,
                                     placement_id=target, ad_id=1)
        if item is not None:
            parameters.append(item)
    data = identity_fixture_camera(shape)
    data["w2c"][0, 3] = ready["frame_id"] * .001  # live callback input; synthetic owner has zero blur
    data.update(frame_id=ready["frame_id"], ad_params_1=parameters)
    return data


class TimedRenderer:
    """Measure the public renderer call without changing its inputs/output."""
    def __init__(self, renderer):
        self.renderer, self.last_ms = renderer, None
        self.mask_builder = renderer.mask_builder

    def render_img(self, data, frame, materials):
        start = perf_counter()
        result = self.renderer.render_img(data, frame, materials)
        self.last_ms = (perf_counter() - start) * 1000.
        return result


def latency_stats(values):
    values = list(values)
    return {**stats(values), "over_30fps_fraction": float(np.mean(np.asarray(values) > 1000. / 30)) if values else None,
            "over_25fps_fraction": float(np.mean(np.asarray(values) > 40.)) if values else None}


def run_case(config, methods, workloads, cpu_python, *, render_warmup=6, ipc_only=False):
    from white_line.protection_compositing import (make_protection_renderer, render_with_protection,
                                                  compose_protection_alpha, composite_reference)
    from scripts.integration.check_protection_renderer import SyntheticIdentityOwner, _data_and_ad
    variants = tuple((method, workload) for method in methods for workload in workloads)
    workers, renderers, proxies, adapters, held = {}, {}, {}, {}, {}
    rows, checks, widths, endings = [], [], [], {}
    baseline_renderer = None
    renderer_sources = runtime = None
    raw_bank = static_artwork()
    if not ipc_only:
        import torch
        import virtualads
        from virtualads import RenderOptions
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the selected GPU interpreter")
        renderer_root = Path(virtualads.__file__).resolve().parent
        renderer_sources = {p.relative_to(renderer_root).as_posix(): file_hash(p) for p in sorted(renderer_root.rglob("*.py"))}
        runtime = dict(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                       gpu_name=torch.cuda.get_device_name(0), numpy_version=np.__version__,
                       python=sys.executable, renderer_package=str(renderer_root))
        options = RenderOptions(frame_layout="HWC", ad_layout="HWC", batch_chunk_size=0)
    try:
        for variant in variants:
            method, workload = variant
            workers[variant] = Worker(cpu_python, {**config, "method": method, "workload": workload})
            held[variant] = deque(maxlen=2)
            if not ipc_only:
                renderers[variant] = make_protection_renderer(SyntheticIdentityOwner(), options, device="cuda:0")
                proxies[variant] = TimedRenderer(renderers[variant])
                if workload == "prepared_workspace":
                    adapters[variant] = PreparedFrameAdvertisement()
                elif workload == "static_projected":
                    adapters[variant] = StaticProjectedAdvertisement(raw_bank, content_version="static-art-1")
        if not ipc_only:
            baseline_renderer = make_protection_renderer(SyntheticIdentityOwner(), options, device="cuda:0")
        index = 0
        while True:
            ready = {v: workers[v].request("next") for v in variants}
            kinds = {r["kind"] for r in ready.values()}
            if len(kinds) != 1:
                raise ValueError("variant input lifecycle differs")
            kind = next(iter(kinds))
            if kind == "finished":
                endings = ready
                break
            if kind == "width_warmup":
                widths.append({"|".join(v): r for v, r in ready.items()})
                continue
            if kind != "frame":
                raise ValueError("unexpected CPU response")
            for key in ("frame_id", "timestamp_ms", "input_sha256"):
                if len({r[key] for r in ready.values()}) != 1:
                    raise ValueError("variants received different current inputs: " + key)
            outputs, local, foregrounds, params, segmented_rows = {}, {}, {}, {}, {}
            shift = index % len(variants)
            order = variants[shift:] + variants[:shift]
            for variant in order:
                worker, current = workers[variant], ready[variant]
                for output, sha in held[variant]:
                    if digest(output) != sha:
                        raise AssertionError("a later render modified an owned NumPy output")
                start = perf_counter()
                segmented = worker.request("process", frame_id=current["frame_id"])
                after_cpu = perf_counter()
                regions = local_regions(worker.arrays["roi_storage"], segmented["regions"], config["shape"])
                foreground = []
                if current["foreground_bbox"] is not None:
                    x0, y0, x1, y1 = current["foreground_bbox"]
                    foreground = [dict(bbox=(x0, y0, x1, y1), mask=worker.arrays["foreground"][y0:y1, x0:x1])]
                method, workload = variant
                data = None
                if ipc_only:
                    output = worker.arrays["frame"].copy()
                else:
                    if current["force_cut"]:
                        renderers[variant].reset_history()
                    proxy = proxies[variant]
                    if workload in ("baseline_prepared_legacy", "prepared_legacy"):
                        data, materials = _data_and_ad(worker.arrays["frame"], worker.arrays["ad"], worker.arrays["ad_alpha"])
                        data.update(frame_id=current["frame_id"], imgs_raw_version=current["frame_id"])
                        output = render_with_protection(proxy, data, worker.arrays["frame"], materials,
                                                        regions, foreground_items=foreground)
                    elif workload == "prepared_workspace":
                        output = adapters[variant].render(proxy, worker.arrays["frame"], worker.arrays["ad"],
                            worker.arrays["ad_alpha"], regions, frame_id=current["frame_id"], foreground_items=foreground)
                    else:
                        data = static_parameters(current, config["shape"])
                        output = adapters[variant].render(proxy, data, worker.arrays["frame"], regions,
                                                          foreground_items=foreground)
                finished = perf_counter()
                renderer_ms = None if ipc_only else proxies[variant].last_ms
                row = dict(method=method, workload=workload, case=config["case"], live_index=index,
                    frame_id=current["frame_id"], phase="renderer_warmup" if index < render_warmup else "measured",
                    force_cut=current["force_cut"], order=["|".join(v) for v in order],
                    cpu_process_ms=segmented["cpu_process_ms"], roi_pack_ms=segmented["roi_pack_ms"],
                    cpu_request_roundtrip_ms=(after_cpu - start) * 1000.,
                    render_with_preparation_ms=(finished - after_cpu) * 1000., renderer_call_ms=renderer_ms,
                    frontend_preparation_ms=None if ipc_only else (finished - after_cpu) * 1000. - renderer_ms,
                    direct_end_to_end_ms=(finished - start) * 1000.,
                    prepared_ad_generation_ms_excluded=current["prepared_ad_generation_ms_excluded"],
                    input_sha256=current["input_sha256"], output_sha256=digest(output),
                    local_region_count=len(regions), roi_payload_bytes=segmented["roi_payload_bytes"],
                    local_bboxes=[r["bbox"] for r in regions],
                    local_alpha_sha256=[r.get("alpha_sha256") for r in segmented["regions"]],
                    foreground_bbox=current["foreground_bbox"],
                    motion_mode=config["motion_mode"], motion=segmented["motion"],
                    advertisement_bboxes=None if data is None else [p["bbox"] for p in data["ad_params_1"]])
                rows.append(row)
                outputs[variant], local[variant], foregrounds[variant], params[variant] = output, regions, foreground, data
                segmented_rows[variant] = segmented
                held[variant].append((output, digest(output)))
            # Exact same-fixture checks are outside all measurement intervals.
            for method in methods:
                for before in ("baseline_prepared_legacy", "prepared_legacy"):
                    left, right = (method, before), (method, "prepared_workspace")
                    if left not in outputs or right not in outputs:
                        continue
                    for key in ("ad_sha256", "ad_alpha_sha256"):
                        if ready[left][key] != ready[right][key]:
                            raise AssertionError("prepared fixtures do not have identical current advertisement pixels")
                    if not np.array_equal(outputs[left], outputs[right]):
                        raise AssertionError("before/after optimization changed same-fixture output pixels: " + before)
                    if [r.get("alpha_sha256") for r in segmented_rows[left]["regions"]] != [r.get("alpha_sha256") for r in segmented_rows[right]["regions"]]:
                        raise AssertionError("same-fixture algorithms returned different local masks")
                    checks.append(dict(kind="same_fixture_exact", comparison=before + "->prepared_workspace",
                                       method=method, live_index=index, max_uint8_error=0))
            if not ipc_only and index in {0, render_warmup, config["live_frames"] // 2, config["live_frames"] - 1}:
                for variant in variants:
                    current, arrays = ready[variant], workers[variant].arrays
                    if variant[1] == "static_projected":
                        data = dict(params[variant])
                        data["imgs_raw_version"] = "static-art-1"
                        bank = raw_bank
                    else:
                        data, bank = _data_and_ad(arrays["frame"], arrays["ad"], arrays["ad_alpha"])
                        data.update(frame_id=current["frame_id"], imgs_raw_version=current["frame_id"])
                    # This independent renderer starts fresh camera history for
                    # each check. Identity fixture callbacks ignore that history.
                    baseline_renderer.reset_history()
                    unprotected = baseline_renderer.render_img(data, arrays["frame"], bank)
                    items = [dict(bbox=r["bbox"], mask=r["protection_alpha"]) for r in local[variant]] + foregrounds[variant]
                    union = compose_protection_alpha(config["shape"], items)
                    expected = composite_reference(arrays["frame"], unprotected, union)
                    error = np.abs(outputs[variant].astype(np.int16) - expected.astype(np.int16))
                    if error.max(initial=0) > 1:
                        raise AssertionError("live protection differs from actual-renderer reference")
                    for value, reference in ((1., arrays["frame"]), (0., unprotected)):
                        if not np.array_equal(outputs[variant][union == value], reference[union == value]):
                            raise AssertionError("protection alpha endpoint changed pixels")
                    actual_union = renderers[variant].mask_builder.build(items, height=config["shape"][0], width=config["shape"][1],
                        device=torch.device("cuda:0")).detach().cpu().numpy()
                    if not np.array_equal(actual_union, union):
                        raise AssertionError("local mask union changed")
                    checks.append(dict(kind="renderer_protection_reference", method=variant[0], workload=variant[1], live_index=index,
                                       max_uint8_error=int(error.max(initial=0)), exact_alpha_endpoints=True, exact_local_union=True))
            index += 1
            if index % 15 == 0:
                print(json.dumps(dict(progress_case=config["case"], live_frames_completed=index,
                                      live_frames_total=config["live_frames"], motion_mode=config["motion_mode"])), flush=True)
        profiles = {"|".join(v): {key: value["profile"] for key, value in end["profiles"].items()} for v, end in endings.items()}
        if len({json_hash(value) for value in profiles.values()}) != 1:
            raise AssertionError("variants did not share the same frozen width profile")
        if not ipc_only and renderer_sources != {p.relative_to(renderer_root).as_posix(): file_hash(p) for p in sorted(renderer_root.rglob("*.py"))}:
            raise RuntimeError("renderer sources changed during measurement")
        caches = {} if ipc_only else {"|".join(v): dict(assets=r.executor.cache_info(), masks=r.mask_builder.cache_info()) for v, r in renderers.items()}
        input_storage = {"|".join(v): (a.workspace_info() if isinstance(a, PreparedFrameAdvertisement) else a.material_info()) for v, a in adapters.items()}
    finally:
        pending_error = sys.exc_info()[0] is not None
        cleanup_errors = []
        for renderer in [*renderers.values(), baseline_renderer]:
            if renderer is not None:
                try:
                    renderer.close()
                except Exception as error:
                    cleanup_errors.append(error)
        for values in held.values():
            for output, sha in values:
                if digest(output) != sha:
                    cleanup_errors.append(AssertionError("renderer close modified an owned output"))
        for worker in workers.values():
            try:
                worker.close()
            except Exception as error:
                cleanup_errors.append(error)
        if cleanup_errors and not pending_error:
            raise cleanup_errors[0]
    timing_keys = ("cpu_process_ms", "roi_pack_ms", "cpu_request_roundtrip_ms", "render_with_preparation_ms",
                   "renderer_call_ms", "frontend_preparation_ms", "direct_end_to_end_ms")
    summary = {}
    for method, workload in variants:
        selected = [r for r in rows if r["method"] == method and r["workload"] == workload and r["phase"] == "measured"]
        summary[method + "|" + workload] = {key: latency_stats(r[key] for r in selected if r[key] is not None) for key in timing_keys}
    return dict(config=config, rows=rows, summary=summary, correctness_checks=checks, width_warmup=widths,
                frozen_width_profiles=profiles, runtime=runtime, renderer_source_sha256=renderer_sources,
                workers={"|".join(v): w.metadata for v, w in workers.items()}, caches_before_close=caches,
                baseline_loaded_modules={"|".join(v): r.get("baseline_loaded_modules") for v, r in endings.items()},
                input_storage=input_storage, output_ownership_verified=True)


def gpu_adapter_contract_checks():
    """Small live-value checks, outside latency samples and renderer warmups."""
    from virtualads import RenderOptions
    from scripts.integration.check_protection_renderer import SyntheticIdentityOwner, _data_and_ad, _fixture
    from white_line.protection_compositing import make_protection_renderer, render_with_protection
    options = RenderOptions(frame_layout="HWC", ad_layout="HWC", batch_chunk_size=0)
    renderer = make_protection_renderer(SyntheticIdentityOwner(), options, device="cuda:0")
    reference = make_protection_renderer(SyntheticIdentityOwner(), options, device="cuda:0")
    prepared = PreparedFrameAdvertisement()
    source = np.full((18, 25, 4), [70., 180., 230., 210.], np.float32)
    static = StaticProjectedAdvertisement({("moving", 1): source}, content_version="same-frame-probe-0")
    records, retained = [], []
    try:
        frame, regions, foreground = _fixture(0)
        ad = np.full_like(frame, [50, 180, 220])
        alpha = np.full(frame.shape[:2], .63, np.float32)
        camera = identity_fixture_camera(frame.shape)
        for index in range(3):
            frame[4:14, 5:15, 0] = 30 + 35 * index
            ad[8:20, 7:22, 1] = 70 + 45 * index
            alpha[10:25, 9:30] = .35 + .1 * index
            regions[0]["protection_alpha"][4:12, 3:9] = .4 + .1 * index
            camera["K"][0, 0] += 2.
            camera["w2c"][0, 3] += .01
            data, materials = _data_and_ad(frame, ad, alpha)
            data.update(camera)
            data.update(frame_id=7, imgs_raw_version=index)
            expected = render_with_protection(reference, data, frame, materials, regions, foreground_items=foreground)
            actual = prepared.render(renderer, frame, ad, alpha, regions, frame_id=7, camera=camera,
                                     foreground_items=foreground)
            if not np.array_equal(expected, actual):
                raise AssertionError("same frame ID hid a changed prepared input")
            retained.append((actual, digest(actual)))
            records.append(dict(workload="prepared_workspace", step=index, repeated_frame_id=7, exact=True))
        renderer.reset_history()
        reference.reset_history()
        transform = np.eye(3)
        transform[0, 2], transform[1, 2] = 20., 16.
        for index in range(3):
            transform[0, 2] += 9.
            camera["w2c"][1, 3] += .01
            frame[6:19, 8:21, 1] = 100 + 40 * index
            regions[0]["protection_alpha"][10:20, 3:9] = .2 + .3 * index
            parameter = project_ad_parameters(frame.shape, transform, np.eye(3), source.shape[:2],
                                               placement_id="moving", ad_id=1)
            data = {**camera, "frame_id": 9, "ad_params_1": [parameter], "imgs_raw_version": "same-frame-probe-0"}
            if index == 2:
                source[..., 1] = 80
                static.replace_materials({("moving", 1): source}, content_version="same-frame-probe-1")
                data["imgs_raw_version"] = "same-frame-probe-1"
            expected = render_with_protection(reference, data, frame, {("moving", 1): source}, regions,
                                             foreground_items=foreground)
            actual = static.render(renderer, data, frame, regions, foreground_items=foreground)
            if not np.array_equal(expected, actual):
                raise AssertionError("same frame ID hid a changed static projection/camera/mask/frame or replaced artwork")
            retained.append((actual, digest(actual)))
            records.append(dict(workload="static_projected", step=index, repeated_frame_id=9, exact=True,
                                content_version=data["imgs_raw_version"]))
        # Exercise the actual renderer's z+1e-8 sampling, which would expose
        # unnormalized inverse matrices for extremely scaled equivalent H.
        camera_h = np.array([[1.8, .1, 12.], [.05, 1.6, 17.], [.001, -.0003, 1.]])
        first_scaled = None
        for scale in (1., 1e12, -1e12, 1e-12, -1e-12):
            parameter = project_ad_parameters(frame.shape, scale * camera_h, np.eye(3), source.shape[:2],
                                               placement_id="moving", ad_id=1)
            data = {**camera, "frame_id": 9, "ad_params_1": [parameter]}
            actual = static.render(renderer, data, frame, regions, foreground_items=foreground)
            if first_scaled is None:
                first_scaled = actual
            elif not np.array_equal(first_scaled, actual):
                raise AssertionError("equivalent positive/negative-scaled H changed actual GPU pixels")
            retained.append((actual, digest(actual)))
            records.append(dict(workload="static_projected_h_scale", scale=scale, exact=True))
    finally:
        renderer.close()
        reference.close()
    if any(digest(output) != sha for output, sha in retained):
        raise AssertionError("later frame or close modified a retained contract-check output")
    return dict(checks=records, output_ownership_verified=True, scope="small live same-frame-ID updates; not a timing sample")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ipc-only", action="store_true", help="CPU protocol smoke; never GPU performance evidence")
    parser.add_argument("--cpu-python", type=Path, default=Path(os.environ.get("WHITE_LINE_CPU_PYTHON", str(ROOT.parent / "env/court_detector/Scripts/python.exe"))))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--cases", nargs="+", default=["projection_jitter", "zoom_cut_occlusion"], choices=["parent_rescue", "projection_jitter", "zoom_cut_occlusion"])
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--live-frames", type=int, default=60)
    parser.add_argument("--renderer-warmup", type=int, default=6)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--motion-mode", choices=("supplied", "estimated"), default="estimated")
    parser.add_argument("--snapshot", type=Path, default=ROOT / "outputs/realtime_baseline_b509909/source_snapshot")
    parser.add_argument("--snapshot-manifest", type=Path, default=ROOT / "outputs/realtime_baseline_b509909/snapshot_manifest.json")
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
    if args.renderer_warmup < 0 or args.live_frames <= args.renderer_warmup or args.warmup_frames < 0:
        parser.error("require nonnegative warmups and more live frames than renderer warmup")
    if len(set(args.methods)) != len(args.methods) or len(set(args.workloads)) != len(args.workloads):
        parser.error("duplicate methods/workloads are not allowed")
    if min(args.width, args.height) < 32 or not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("invalid image dimensions or fps")
    gpu_python = Path(os.environ.get("PASTE_GPU_PYTHON", str(ROOT.parent / "env/paste_gpu_performance/Scripts/python.exe")))
    if not args.ipc_only and Path(sys.executable).resolve() != gpu_python.resolve():
        return subprocess.call([str(gpu_python), str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
    sources = execution_hashes()
    contract_checks = None if args.ipc_only else gpu_adapter_contract_checks()
    cases = []
    for case in args.cases:
        config = dict(case=case, shape=[args.height, args.width], warmup_frames=args.warmup_frames,
                      live_frames=args.live_frames, fps=args.fps, seed=args.seed,
                      motion_mode=args.motion_mode,
                      snapshot=str(args.snapshot.resolve()), snapshot_manifest=str(args.snapshot_manifest.resolve()))
        result = run_case(config, tuple(args.methods), tuple(args.workloads), args.cpu_python,
                          render_warmup=args.renderer_warmup, ipc_only=args.ipc_only)
        cases.append(result)
        print(json.dumps(dict(case=case, summary=result["summary"]), indent=2), flush=True)
    if execution_hashes() != sources:
        raise RuntimeError("execution sources changed during the measurement")
    report = dict(schema="realtime-renderer-e2e-v1", mode="cpu_ipc_smoke_no_gpu" if args.ipc_only else "actual_cpu_segmentation_to_cuda_numpy",
        source_sha256=sources, cases=cases, live_value_contract_checks=contract_checks,
        notes=["baseline_prepared_legacy loads the verified immutable baseline CPU package alias; prepared_legacy uses current CPU with old material construction; prepared_workspace uses current CPU plus the reusable adapter. Both before/after pairs share exact prewarped full-frame RGBA pixels and require exact complete-output equality on every frame.",
               "Static projected is a different workload: three fixed 128x256 RGBA materials, current finite projected bbox/m_inv, stable content revision. It is not a same-output optimization of the prepared fixture.",
               "Every timed E2E interval performs live current FullLineSegmenter processing, local ROI packing, command/response IPC, input adaptation, complete ImageRenderer compositing and synchronized independently owned full-frame NumPy output.",
               "Decoding/input generation, width warmup/profile freeze, foreground source preparation, and prepared-fixture CPU ad warps occur outside the live timer. The excluded ad warp cost is recorded separately and is never added to the end-to-end statistic or counted as static-workload speedup.",
               "Static workload performs current projection preparation inside the live timer and performs no CPU advertisement warp. Scene motion/occlusion and foreground protection remain live.",
               "motion_mode=estimated removes the generated motion homography only from algorithm inputs, so the timed segmenter runs actual background LK/RANSAC. Actual motion source, confidence and estimate diagnostics are recorded per frame. The supplied mode instead times tracking with a known independent motion H and excludes motion estimation.",
               "SyntheticIdentityOwner and identity distortion/blur are explicitly acceptance-fixture callbacks. Production camera/Gaussian callbacks, encode, network, and queueing are outside this measured system.",
               "One persistent isolated CPU worker and renderer per method/workload; variants are serial with rotating order. Width profiles are shared by value and checked. No precomputed segmentation mask is loaded.",
               "Mean/P95 and 30fps/25fps budget exceedance are measured latency statistics; FPS acceptance still requires the unmeasured production pipeline components.",
               "Renderer call timer includes its public three-argument entry. Frontend preparation is the remaining observed interval including local ROI reconstruction, packing/validation and protection attachment; stage percentiles must not be summed."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(jsonable(report), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
