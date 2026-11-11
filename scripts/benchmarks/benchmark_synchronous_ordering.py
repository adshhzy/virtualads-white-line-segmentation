"""Compare ordered core calls with synchronous, out-of-order caller threads.

Every input has exactly one caller and one returned result. Ordered mode restores
source order before updating tracking; independent mode permits overlapping
stateless calls and compares them against a fresh-state oracle. Arrival, admission/ordering wait, core computation and total
blocking call latency are reported separately. No camera estimation, renderer,
GPU work, input generation or hash/scoring work is inside the core intervals.
"""
from __future__ import annotations

import argparse
import html
from copy import deepcopy
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path
import sys
from threading import Event, Lock, Thread, get_ident
from time import perf_counter, sleep

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmarks.benchmark_realtime import (canonical, compare_results, execution_sources,
    file_hash, input_record, jsonable, native_backend_record, observation_workload,
    output_record, statistics, verify_native_backend)


@dataclass
class Packet:
    image: np.ndarray
    scene_id: str
    frame_id: int
    timestamp_ms: float
    phase: str
    world_to_image: np.ndarray | None
    parent_segments_world: np.ndarray | None
    segments_world: np.ndarray | None
    motion_h: np.ndarray | None
    force_cut: bool
    occlusion_mask: np.ndarray | None
    priors: dict
    parent_priors: dict
    metadata: dict


def packet_from_sample(sample):
    """Do not retain the generator's large evaluation-only ground-truth arrays."""
    return Packet(**{name: getattr(sample, name) for name in Packet.__dataclass_fields__})


def view_matrix(view, shape):
    """In-frame synthetic zoom/crop, without changing the source generator.

    At 1080p the one-line viewport is x=480..1440 around midfield. The two-line
    viewport is x=430..1906.9 and includes midfield plus the right penalty front.
    Both source rectangles fit inside the original 1920x1080 frame. The
    three-line view is the unmodified source frame, with an identity transform.
    """
    height, width = shape
    if view == "three":
        return np.eye(3, dtype=np.float64)
    if view not in ("one", "two"):
        raise ValueError("view must be one, two or three")
    zoom = 2. if view == "one" else 1.3
    left = width * (.25 if view == "one" else 430. / 1920.)
    top = height * (1 - 1 / zoom) * .5
    return np.array([[zoom, 0., -zoom * left],
                     [0., zoom, -zoom * top], [0., 0., 1.]], np.float64)


def transformed_view(sample, view):
    """Transform image and supplied geometry together; no inferred camera data."""
    packet = packet_from_sample(sample)
    height, width = packet.image.shape[:2]
    transform = view_matrix(view, (height, width))
    packet.image = cv2.warpPerspective(packet.image, transform, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(30, 90, 40))
    if packet.occlusion_mask is not None:
        packet.occlusion_mask = cv2.warpPerspective(packet.occlusion_mask, transform,
            (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    packet.world_to_image = transform @ packet.world_to_image
    if packet.motion_h is not None:
        packet.motion_h = transform @ packet.motion_h @ np.linalg.inv(transform)
    packet.metadata = dict(packet.metadata,
        benchmark_view=view, benchmark_view_transform=transform.tolist(),
        benchmark_view_source=("unchanged synthetic generator frame; identity transform without zoom/crop"
            if view == "three" else "constant in-frame zoom/crop of the unchanged synthetic generator"),
        expected_observed_parents={"one": 1, "two": 2, "three": 3}[view])
    return packet


def arrival_permutation(size):
    if not 1 <= size <= 4:
        raise ValueError("A disorder batch must contain 1..4 inputs")
    return list(dict.fromkeys(index for index in (size - 1, 1, 0, 2) if index < size))


def bounded_batches(samples):
    """First two inputs, then groups of four, so cuts can cross batch boundaries."""
    iterator = iter(samples)
    size = 2
    while batch := list(islice(iterator, size)):
        yield batch
        size = 4


class RecordingCore:
    """Only small tracing around the same core implementation on both routes."""
    def __init__(self, core):
        self.core = core
        self.calls = []
        self.max_active = 0
        self._active = 0
        self._lock = Lock()

    def _call(self, method, *args, **kwargs):
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            self.calls.append((kwargs.get("scene_id", "default"), int(args[1]), float(args[2])))
        try:
            return getattr(self.core, method)(*args, **kwargs)
        finally:
            with self._lock:
                self._active -= 1

    def process(self, *args, **kwargs):
        return self._call("process", *args, **kwargs)

    def process_projected(self, *args, **kwargs):
        return self._call("process_projected", *args, **kwargs)

    def close(self):
        return self.core.close()


def core_call_arguments(packet, new_shot):
    common = dict(scene_id=packet.scene_id, occlusion_mask=packet.occlusion_mask,
        force_cut=bool(packet.force_cut or new_shot),
        calibration_confidence=packet.metadata.get("calibration_confidence", 1.),
        motion_h=None if new_shot else packet.motion_h)
    if packet.world_to_image is None:
        return "process_projected", dict(common, priors=packet.priors,
                                         parent_priors=packet.parent_priors)
    return "process", dict(common, world_to_image=packet.world_to_image,
        parent_segments_world=packet.parent_segments_world, segments_world=packet.segments_world)


def _received(controller):
    return controller.snapshot()["counters"]["received"]


def run_thread_batch(controller, batch, *, timeout_s=30.):
    """Each external thread blocks for its own result; no Future API is used.

    Gates model the already-completed upstream work. Receipt counters ensure
    the intended arrival permutation actually enters the adapter, regardless of
    OS thread scheduling. Gate waits model upstream readiness before the blocking
    call timer. Later packets may wait for these deliberately gated earlier
    packets; their ordering wait is not a real upstream-system measurement.
    """
    gates = [Event() for _ in batch]
    results, timings, caller_ids = [None] * len(batch), [None] * len(batch), [None] * len(batch)
    errors, lock, failed = [], Lock(), Event()

    def caller(index):
        gates[index].wait()
        packet, sequence, shot, method, kwargs = batch[index]
        caller_ids[index] = get_ident()
        started = perf_counter()
        try:
            results[index] = getattr(controller, method)(packet.image, packet.frame_id,
                packet.timestamp_ms, input_seq=sequence, shot_seq=shot,
                motion_from_input_seq=(sequence-1 if kwargs["motion_h"] is not None else None),
                **kwargs)
        except BaseException as error:
            with lock:
                errors.append(error)
            failed.set()
        finally:
            timings[index] = (perf_counter()-started)*1000.

    threads = [Thread(target=caller, args=(index,), name=f"sync-frame-{batch[index][1]}")
               for index in range(len(batch))]
    for thread in threads:
        thread.start()
    arrivals = []
    deadline = perf_counter()+timeout_s
    received = _received(controller)
    try:
        for offset, index in enumerate(arrival_permutation(len(batch)), 1):
            arrivals.append(batch[index][1])
            gates[index].set()
            while _received(controller) < received+offset:
                if failed.is_set():
                    raise errors[0]
                if perf_counter() >= deadline:
                    raise TimeoutError("Synchronous benchmark receipt gate timed out")
                # Python uses a high-resolution Windows sleep. Event.wait can
                # round this tiny coordinator interval to a legacy timer tick.
                # This is upstream arrival coordination, never core work.
                sleep(.0005)
        for thread in threads:
            thread.join(timeout=max(0., deadline-perf_counter()))
        if any(thread.is_alive() for thread in threads):
            raise TimeoutError("A synchronous caller did not return its own frame")
        if errors:
            raise errors[0]
        return results, timings, caller_ids, arrivals
    except BaseException as error:
        controller.abort(error)
        raise
    finally:
        for gate in gates:
            gate.set()
        for thread in threads:
            thread.join(timeout=timeout_s)


def summarize(rows):
    comparisons = [row["comparison"] for row in rows]
    keys = ("admission_wait_ms", "ordering_wait_ms", "compute_ms", "total_ms")
    return dict(frames=len(rows), processed=len(comparisons),
        numeric_exact_frames=sum(c["numeric_exact"] for c in comparisons),
        bitwise_exact_frames=sum(c["bitwise_exact"] for c in comparisons),
        failed_frames=0, dropped_frames=0,
        serial_core_wall_ms=statistics([r["serial_wall_ms"] for r in rows]),
        synchronous_call_wall_ms=statistics([r["call_wall_ms"] for r in rows]),
        pipeline_ms={key: statistics([r["pipeline_ms"].get(key, 0.) for r in rows])
            for key in sorted({key for row in rows for key in row["pipeline_ms"]})},
        ordering={key: statistics([r["ordering"][key] for r in rows]) for key in keys},
        non_wait_non_compute_ms_derived=statistics([r["ordering"]["total_ms"]-
            r["ordering"]["admission_wait_ms"]-r["ordering"]["ordering_wait_ms"]-
            r["ordering"]["compute_ms"] for r in rows]),
        alpha_max_abs_difference=max((c["arrays"]["protection_alpha"]["max_abs_difference"] or 0.
            for value in comparisons for c in value["regions"]), default=0.),
        geometry_max_abs_difference=max((c["max_abs_difference"] or 0. for value in comparisons
            for region in value["regions"] for c in region["geometry"].values()), default=0.),
        observed_parents={str(count): sum(r["observed_parents"] == count for r in rows)
            for count in sorted({r["observed_parents"] for r in rows})})


def save_review(packet, result, destination):
    """Reference overlay and alpha only; entirely outside inference timing."""
    from white_line.protection_compositing import (composite_ad, compose_protection_alpha,
        protection_mask_items)
    shape = packet.image.shape[:2]
    alpha = compose_protection_alpha(shape, protection_mask_items(result.regions))
    ad = np.full_like(packet.image, (180, 45, 150))
    ad_alpha = np.full(shape, .8, np.float32)
    foreground = None if packet.occlusion_mask is None else (packet.occlusion_mask != 0).astype(np.float32)
    composite, _ = composite_ad(packet.image, ad, ad_alpha, alpha, foreground)
    heat = np.zeros_like(packet.image)
    heat[:, :, 1] = np.rint(alpha*255).astype(np.uint8)
    panels = []
    for title, source in (("Original", packet.image), ("Reference ad composite", composite),
                          ("Protection alpha (green)", heat)):
        height = 400
        width = max(160, round(source.shape[1]*height/source.shape[0]))
        panel = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
        panel = cv2.copyMakeBorder(panel, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(panel, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, .42, (240, 240, 240), 1, cv2.LINE_AA)
        panels.append(panel)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), np.concatenate(panels, axis=1)):
        raise OSError("Cannot write review image")


def run_dataset(name, packets, profile_holder, output, args):
    from white_line.full_line import FullLineSegmenter
    from white_line.synchronous_ordering import SynchronousOrderedSegmenter
    output.mkdir(parents=True, exist_ok=False)
    # Synthetic generators finish their disjoint warmup before their first live
    # packet. Peeking one bounded packet makes the shared profile available.
    iterator = iter(packets)
    first = next(iterator)
    profile = deepcopy(profile_holder.get("profile"))
    options = dict(estimate_motion=False, observer_mode="lsd", tracking_mode="ema",
        observer_workers=args.observer_workers, observer_execution=args.observer_execution,
        observer_options={"backend": args.backend})
    if profile is not None:
        options["width_profile"] = profile
    reference = RecordingCore(FullLineSegmenter(**deepcopy(options)))
    candidate = RecordingCore(FullLineSegmenter(**deepcopy(options)))
    processing_mode = getattr(args, "processing_mode", "ordered")
    controller = SynchronousOrderedSegmenter(candidate, first_input_seq=0,
        processing_mode=processing_mode,
        max_reorder=3, max_in_flight=5, wait_timeout_s=30., close_core=True)
    startup = {}
    rows, expected_calls, arrivals = [], [], []
    last_scene, shot, sequence = None, -1, 0
    try:
        for label, core in (("reference", reference), ("candidate", candidate)):
            started = perf_counter()
            info = core.core.start_observers()
            startup[label] = dict(wall_ms=(perf_counter()-started)*1000., info=info)

        def source():
            nonlocal first
            initial, first = first, None
            yield initial
            initial = None
            yield from iterator

        with (output/"frames.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for packets_batch in bounded_batches(source()):
                batch, serial, serial_times, inputs = [], [], [], []
                for packet in packets_batch:
                    new_shot = packet.scene_id != last_scene or packet.force_cut
                    if new_shot:
                        shot += 1
                    last_scene = packet.scene_id
                    method, kwargs = core_call_arguments(packet, new_shot)
                    inputs.append(input_record(packet))
                    expected_calls.append((packet.scene_id, packet.frame_id, packet.timestamp_ms))
                    batch.append((packet, sequence, shot, method, kwargs))
                    started = perf_counter()
                    # An ordinary ordered core forced to start afresh on every
                    # frame is an independent numerical oracle. Its configuration
                    # and observation/raster functions remain identical.
                    oracle_options = dict(kwargs)
                    if processing_mode == "independent":
                        oracle_options.update(force_cut=True, motion_h=None)
                    serial.append(getattr(reference, method)(packet.image, packet.frame_id,
                        packet.timestamp_ms, **oracle_options))
                    serial_times.append((perf_counter()-started)*1000.)
                    if input_record(packet) != inputs[-1]:
                        raise ValueError("Ordered reference modified its input")
                    sequence += 1
                results, call_times, callers, entered = run_thread_batch(controller, batch)
                arrivals.extend(entered)
                for index, ((packet, seq, epoch, _, _), before, after) in enumerate(zip(batch, serial, results)):
                    if input_record(packet) != inputs[index]:
                        raise ValueError("Synchronous ingress modified its input")
                    if after.frame_id != packet.frame_id or after.timestamp_ms != packet.timestamp_ms:
                        raise ValueError("A caller received another frame's result")
                    ordering = after.diagnostics["ordering"]
                    if ordering["input_seq"] != seq or ordering["shot_seq"] != epoch:
                        raise ValueError("A caller received another ordering identity")
                    if ordering["execution_thread_id"] != callers[index]:
                        raise ValueError("A frame was executed outside its own synchronous caller thread")
                    parents = after.diagnostics.get("parents", {})
                    observed = sum(p.get("observation") is not None for p in parents.values())
                    expected = packet.metadata.get("expected_observed_parents", 1)
                    if observed != expected:
                        raise ValueError(f"{name}: expected {expected} observed parent(s), got {observed}")
                    row = dict(input_seq=seq, shot_seq=epoch, scene_id=packet.scene_id,
                        frame_id=packet.frame_id, timestamp_ms=packet.timestamp_ms,
                        input=inputs[index], source_metadata=jsonable(packet.metadata),
                        caller_thread_id=callers[index], serial_wall_ms=serial_times[index],
                        call_wall_ms=call_times[index], ordering=jsonable(ordering),
                        comparison=compare_results(before, after), observed_parents=observed,
                        pipeline_ms=jsonable(after.timings_ms),
                        evaluation_motion_h=jsonable(packet.motion_h),
                        workload=observation_workload(after),
                        reference_outputs=output_record(before), synchronous_outputs=output_record(after))
                    local_index = seq % args.live_frames if name == "seven_derived" else seq
                    if getattr(args, "review", False) and (name == "seven_static" or
                            local_index in (0, args.live_frames//2, args.live_frames-1)):
                        relative = f"review/{seq:06d}.jpg"
                        save_review(packet, after, output/relative)
                        row["review_image"] = relative
                    rows.append(row)
                    stream.write(canonical(row)+"\n")
                stream.flush()
                # Release this batch before the generator materializes the
                # next one. Rows retain hashes/geometry metadata, not images.
                batch.clear()
                packets_batch.clear()
                serial.clear()
                results.clear()
                inputs.clear()
                packet = before = after = kwargs = _ = None
        snapshot = controller.snapshot()
        if reference.calls != expected_calls or Counter(candidate.calls) != Counter(expected_calls):
            raise ValueError("The core was not called exactly once per source frame")
        if processing_mode == "ordered" and candidate.calls != expected_calls:
            raise ValueError("The ordered core was not called in source order")
        if reference.max_active != 1 or (processing_mode == "ordered" and candidate.max_active != 1):
            raise ValueError("A stateful core was called concurrently")
        if snapshot["counters"]["processed"] != len(rows):
            raise ValueError("Ingress processed count disagrees with returned frames")
        identities = {identity: index for index, identity in enumerate(expected_calls)}
        report = dict(schema="synchronous-ordering-dataset-v1", dataset=name,
            processing_mode=processing_mode,
            summary=summarize(rows), profile=profile, startup=startup,
            arrival_order=arrivals, core_processing_order=[identities[identity] for identity in candidate.calls],
            source_calls=expected_calls, ingress_snapshot=snapshot,
            max_core_calls_in_parallel=candidate.max_active, max_cached_input_packets=4,
            frames_file="frames.jsonl", frames_sha256=file_hash(output/"frames.jsonl"))
        (output/"report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8", newline="\n")
        if getattr(args, "review", False):
            cards = "\n".join(f'<figure><figcaption>input_seq={r["input_seq"]}, '
                f'{html.escape(r["scene_id"])}</figcaption><img src="{r["review_image"]}"></figure>'
                for r in rows if "review_image" in r)
            (output/"index.html").write_text('<!doctype html><meta charset="utf-8">'
                '<style>body{background:#171c24;color:#eee;font:16px sans-serif}img{max-width:100%}'
                'figure{margin:20px 0}figcaption{margin:10px 0}</style>'
                f'<h1>{html.escape(name)} / {processing_mode}</h1>'
                '<p>Reference full-coverage colour overlay; not production ad placement. '
                'External foreground mask is unioned with protection.</p>'+cards, encoding="utf-8")
        return report
    finally:
        try:
            controller.close()
        finally:
            reference.close()


def synthetic_packets(view, profile_holder, args):
    from white_line.baselines.full_line_v1.full_line import FullLineSegmenter as WidthReference
    from experiments.scenes.full_line_scenes import iter_full_line_sequence
    reference = WidthReference(estimate_motion=False)
    for sample in iter_full_line_sequence(args.case, warmup_frames=args.warmup_frames,
            live_frames=args.live_frames, shape=(args.height, args.width), fps=args.fps, seed=args.seed):
        if sample.phase == "warmup":
            reference.observe_warmup(sample.image, sample.frame_id, sample.timestamp_ms,
                world_to_image=sample.world_to_image,
                parent_segments_world=sample.parent_segments_world, segments_world=sample.segments_world,
                scene_id=sample.scene_id, occlusion_mask=sample.occlusion_mask)
            continue
        if "profile" not in profile_holder:
            profile_holder["profile"] = reference.freeze_widths(fallback_widths=.12)
        yield transformed_view(sample, view)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", choices=("seven", "synthetic"), default=["seven", "synthetic"])
    parser.add_argument("--views", nargs="+", choices=("one", "two", "three"), default=["one", "two"],
        help="one/two use zoomed crops; three uses the original full view (use projection_jitter to keep all three parents visible)")
    parser.add_argument("--case", choices=("parent_rescue", "projection_jitter", "zoom_cut_occlusion"), default="zoom_cut_occlusion")
    parser.add_argument("--warmup-frames", type=int, default=18)
    parser.add_argument("--live-frames", type=int, default=24)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=float, default=30.)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--backend", choices=("auto", "python", "native"), default="auto")
    parser.add_argument("--processing-mode", choices=("ordered", "independent"), default="ordered")
    parser.add_argument("--review", action="store_true", help="Save sparse composites outside inference timing")
    parser.add_argument("--observer-workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--observer-execution", choices=("thread", "process"), default="process")
    parser.add_argument("--opencv-threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite existing ordering evidence")
    if args.opencv_threads < 1 or args.live_frames < 1 or args.warmup_frames < 0:
        raise ValueError("Invalid frame/thread counts")
    if len(set(args.suites)) != len(args.suites) or len(set(args.views)) != len(args.views):
        raise ValueError("Choose each suite/view at most once")
    cv2.setNumThreads(args.opencv_threads)  # Benchmark process only; not a library side effect.
    from experiments.evaluation.evaluate_refined import runtime_metadata
    from experiments.scenes.full_line_scenes import iter_seven_full_line_frames
    native = native_backend_record(args.backend)
    sources = execution_sources()
    args.output.mkdir(parents=True)
    report = dict(schema="synchronous-ordering-benchmark-v1", created_utc=datetime.now(timezone.utc).isoformat(),
        settings=jsonable(vars(args)), runtime=runtime_metadata(), native_backend=native,
        source_sha256_at_start=sources,
        semantics=dict(each_call="synchronous; its originating caller returns only its own result",
            order=("source input_seq, assigned before modeled upstream completion disorder" if args.processing_mode == "ordered"
                   else "no source-order waiting; each frame independent; shared observer resource waits included"),
            oracle=("ordinary source-ordered stateful core" if args.processing_mode == "ordered"
                    else "ordinary ordered core with force_cut=True and no motion on every frame"),
            arrival="first two inputs then batches of up to four, permutation [last,1,0,2]",
            frames="every submitted input processed exactly once; none dropped or skipped",
            identity="source frame_id/PTS and shot epoch retained; cuts applied after reordering",
            borrowing="at most four source packets held; input arrays immutable until every call returns",
            timing="core computation, admission/ordering wait, and whole blocking call latency reported separately",
            excluded="input generation/decoding, historical width warmup, startup, hash/scoring and report I/O",
            caution="bounded ordinal disorder is not a wall-clock waiting bound; this is a synthetic caller burst schedule",
            projection_views="one/two-line views are constant in-frame zoom/crops; three-line view is the unchanged synthetic source with identity transform. Parent counts are checked per frame; selected cases can move parents out of view, so use projection_jitter for a continuous three-parent workload. Not real broadcast footage"),
        datasets={})
    (args.output/"execution_start.json").write_text(json.dumps(jsonable(report), indent=2)+"\n", encoding="utf-8")
    jobs = []
    if "seven" in args.suites:
        jobs.append(("seven_static", (packet_from_sample(s) for s in iter_seven_full_line_frames(
            warmup_frames=0, live_frames=1, derived=False)), {}))
        jobs.append(("seven_derived", (packet_from_sample(s) for s in iter_seven_full_line_frames(
            warmup_frames=0, live_frames=args.live_frames, fps=args.fps, seed=args.seed)), {}))
    if "synthetic" in args.suites:
        for view in args.views:
            holder = {}
            jobs.append((f"synthetic_{args.width}x{args.height}_{view}_line",
                         synthetic_packets(view, holder, args), holder))
    all_summaries = []
    for name, packets, holder in jobs:
        dataset = run_dataset(name, packets, holder, args.output/name, args)
        report["datasets"][name] = dict(report_path=name+"/report.json",
            report_sha256=file_hash(args.output/name/"report.json"), summary=dataset["summary"])
        all_summaries.append(dataset["summary"])
        print(canonical(dict(dataset=name, summary=dataset["summary"])), flush=True)
        if execution_sources() != sources:
            raise ValueError("Execution source changed during ordering benchmark")
        verify_native_backend(native)
    report["source_sha256_at_end"] = execution_sources()
    report["summary"] = dict(frames=sum(s["frames"] for s in all_summaries),
        numeric_exact_frames=sum(s["numeric_exact_frames"] for s in all_summaries),
        bitwise_exact_frames=sum(s["bitwise_exact_frames"] for s in all_summaries),
        failed_frames=0, dropped_frames=0)
    report["status"] = ("exact" if report["summary"]["bitwise_exact_frames"] == report["summary"]["frames"]
                        else "differences")
    (args.output/"report.json").write_text(json.dumps(jsonable(report), indent=2, allow_nan=False)+"\n",
                                         encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    main()
