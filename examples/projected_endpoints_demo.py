"""External projected endpoints -> synchronous segmentation -> ad protection.

Run from a source checkout or an editable install. No camera estimator, width
warm-up, GPU, download, or private input is needed for the portable example.
The synthetic source stands in for the caller's already projected geometry.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import html
import json
from pathlib import Path
import sys
from threading import Barrier, Event, Lock, Thread, get_ident
from time import monotonic, perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from white_line.full_line import FullLineSegmenter  # noqa: E402
from white_line.projected_regions import REGION_IDS  # noqa: E402
from white_line.protection import ProtectedFrameResult  # noqa: E402
from white_line.protection_compositing import composite_ad  # noqa: E402
from white_line.synchronous_ordering import SynchronousOrderedSegmenter  # noqa: E402


@dataclass(frozen=True)
class ExternalProjectedFrame:
    """One caller-owned frame envelope; keep ALL buffers immutable until return.

    Endpoints use this full BGR image's pixel coordinates. Each widths pair is
    the FULL projected paint width at the corresponding endpoints, not radius.
    A frozen dataclass does not make its NumPy arrays/dictionaries read-only.
    The last three fields belong to the compositor, not the line detector.
    """
    frame_bgr: np.ndarray
    frame_id: int
    timestamp_ms: float
    input_seq: int
    shot_seq: int
    scene_id: str
    priors: dict
    parent_priors: dict
    occlusion_mask: np.ndarray | None
    motion_h: np.ndarray | None
    motion_from_input_seq: int | None
    ad_bgr: np.ndarray
    ad_alpha: np.ndarray
    foreground_alpha: np.ndarray


def create_processor(*, runtime="python", first_input_seq=0, frame_shape=(1080, 1920, 3)):
    """Create ONE reusable instance per stream, initially ordered.

    Keep the core's default mode ordered so the wrapper can switch back later.
    No width_profile is needed by process_projected. native-process requires a
    separately built, validated native library; it never builds during calls.
    """
    options = dict(estimate_motion=False, diagnostics_level="minimal",
                   observer_options={"backend": "python", "compute_uncertainty": False})
    if runtime == "native-process":
        from white_line._native_lsd import backend_status
        status = backend_status()
        if not status.get("available") or not status.get("raster_available"):
            raise RuntimeError("Build native evidence/raster first: " + str(status))
        options.update(independent_workers=4, observer_workers=3,
                       observer_execution="process", observer_granularity="auto",
                       tile_group_size=2, raster_backend="native",
                       observer_options={"backend": "native", "compute_uncertainty": False})
    elif runtime != "python":
        raise ValueError("runtime must be python or native-process")
    core = FullLineSegmenter(**options)
    try:
        # Preparing BOTH resources makes the later switch explicit. These calls
        # prepare workers/layouts only; they do not process or warm up frames.
        for mode in ("ordered", "independent"):
            core.start_observers(processing_mode=mode, frame_shape=frame_shape,
                                 occlusion_dtype="uint8")
        return SynchronousOrderedSegmenter(
            core, processing_mode="ordered", first_input_seq=first_input_seq,
            max_reorder=3, max_in_flight=5, wait_timeout_s=30.)
    except BaseException:
        core.close()
        raise


def process_external_frame(processor, packet: ExternalProjectedFrame) -> ProtectedFrameResult:
    """The production integration seam: synchronous, one result for this frame.

    The external system assigns input_seq BEFORE its parallel preprocessing,
    only to main-camera frames it will actually submit. The wrapper owns mode
    selection. Do not pass a per-call processing_mode through this wrapper.
    """
    return processor.process_projected(
        packet.frame_bgr, packet.frame_id, packet.timestamp_ms,
        input_seq=packet.input_seq, shot_seq=packet.shot_seq,
        scene_id=packet.scene_id, priors=packet.priors, parent_priors=packet.parent_priors,
        occlusion_mask=packet.occlusion_mask, calibration_confidence=1.,
        motion_h=packet.motion_h, motion_from_input_seq=packet.motion_from_input_seq)


def composite_external_ad(packet: ExternalProjectedFrame, result: ProtectedFrameResult):
    """CPU reference only: the ad is ALREADY warped into full-frame coordinates.

    Production can pass result.regions straight to render_with_protection and
    avoid a full-frame CPU alpha. Reuse the production renderer serially; its
    thread-safety and camera-history requirements differ from segmentation.
    """
    if (result.frame_id != packet.frame_id or result.timestamp_ms != packet.timestamp_ms
            or result.scene_id != packet.scene_id or result.frame_shape != packet.frame_bgr.shape):
        raise ValueError("Segmentation result does not belong to this source frame")
    line_alpha = result.compose_protection_alpha()
    output, effective_ad_alpha = composite_ad(
        packet.frame_bgr, packet.ad_bgr, packet.ad_alpha, line_alpha,
        foreground_mask=packet.foreground_alpha)
    return output, effective_ad_alpha, line_alpha


def run_concurrent_batch(processor, packets):
    """Demo driver, not a new asynchronous module API.

    Each of at most four caller threads invokes process_external_frame and
    waits for its OWN result. Ordered arrival is deliberately reversed. All
    four source requests have real threads, including the earliest request;
    queuing that request behind four blocked later callers would deadlock.
    Joining a batch also supplies the idle boundary required for mode changes.
    """
    if not packets or len(packets) > 4:
        raise ValueError("Use 1..4 packets per demo batch")
    sequences = [packet.input_seq for packet in packets]
    if sequences != list(range(sequences[0], sequences[0] + len(sequences))):
        raise ValueError("A demo batch must contain consecutive source sequences")
    ordered = processor.processing_mode == "ordered"
    barrier = None if ordered else Barrier(len(packets))
    lock, pulse = Lock(), Event()
    results, errors, call_records = {}, [], {}

    def call(packet):
        try:
            if barrier is not None:
                barrier.wait(timeout=30.)
            thread_id, started = get_ident(), perf_counter()
            result = process_external_frame(processor, packet)
            wall_ms = (perf_counter() - started) * 1000.
            if result.diagnostics["ordering"]["execution_thread_id"] != thread_id:
                raise AssertionError("Wrapper execution left its synchronous caller thread")
            if result.frame_id != packet.frame_id:
                raise AssertionError("A caller received another frame's result")
            with lock:
                results[packet.input_seq] = result
                call_records[packet.input_seq] = dict(caller_thread_id=thread_id, wall_ms=wall_ms)
        except BaseException as error:
            with lock:
                errors.append((packet.input_seq, error))
            processor.abort("Demo caller failed; no pending frame may be skipped")

    threads = []
    try:
        for packet in reversed(packets):
            thread = Thread(target=call, args=(packet,), name=f"caller-{packet.input_seq}")
            threads.append(thread)
            thread.start()
            if ordered and packet.input_seq != sequences[0]:
                # Observe actual registration, rather than assuming a sleep
                # proves arrival order. The earliest thread has not started.
                deadline = monotonic() + 30.
                while packet.input_seq not in processor.snapshot()["registered_sequences"]:
                    with lock:
                        failed = bool(errors)
                    if failed or monotonic() >= deadline:
                        raise RuntimeError("Demo caller did not register for ordered execution")
                    pulse.wait(.001)
        for thread in threads:
            thread.join()
    except BaseException:
        processor.abort("Demo driver interrupted")
        for thread in threads:
            thread.join()
        raise
    if errors:
        sequence, error = errors[0]
        raise RuntimeError(f"Synchronous caller {sequence} failed") from error
    if set(results) != set(sequences):
        raise AssertionError("A frame was dropped or duplicated")
    return results, call_records


def _record(endpoints, widths):
    return {"endpoints": np.asarray(endpoints, np.float64).tolist(),
            "widths": np.asarray(widths, np.float64).tolist()}


def synthetic_external_frame(sequence, *, local_index, shape=(1080, 1920), fps=30.):
    """Replace THIS function with the original system's frame/projection output.

    Camera motion and projected widths are supplied directly, not estimated.
    There are 1, 2, then 3 visible parents per four-frame group. Left parent's
    endpoint leaves the image; internal clipping handles it without truncating
    the caller's geometric definition. One frame per group has missing paint.
    """
    height, width = shape
    shift = 2. * sequence
    centers = (.50 * width, .25 * width, .75 * width)
    count = 1 + (local_index // 4) % 3
    image = np.full((height, width, 3), (36, 105, 42), np.uint8)
    # Grass texture is deterministic and does not consume any detector result.
    image[::7, :, 1] += 3
    parents, targets = {}, {}
    stroke = max(3, int(round(width / 320.)))
    projection_bias = 1.2 * np.sin(sequence * .7)
    for index, region_id in enumerate(REGION_IDS[:count]):
        x = centers[index] + shift
        y0, y1 = (-.10 * height, .94 * height) if index == 1 else (.08 * height, .94 * height)
        true_points = np.array([[x, y0], [x + .055 * height, y1]])
        prior_points = true_points + np.array([projection_bias + 1.5, 0.])
        parents[region_id] = _record(prior_points, [stroke, stroke])
        target_points = prior_points[0] + np.array([[.36], [.64]]) * (prior_points[1] - prior_points[0])
        targets[region_id] = _record(target_points, [stroke, stroke])
        cv2.line(image, tuple(np.rint(true_points[0]).astype(int)),
                 tuple(np.rint(true_points[1]).astype(int)), (225, 232, 225), stroke, cv2.LINE_AA)
        if local_index % 4 == 2:
            midpoint = true_points.mean(0).astype(int)
            cv2.rectangle(image, (midpoint[0] - 2 * stroke, midpoint[1] - height // 18),
                          (midpoint[0] + 2 * stroke, midpoint[1] + height // 18), (70, 94, 91), -1)
    foreground = np.zeros((height, width), np.uint8)
    player_center = (int(centers[0] + shift + .025 * height), height // 2)
    cv2.ellipse(foreground, player_center, (max(4, width // 100), max(8, height // 15)), 0, 0, 360, 1, -1)
    image[foreground != 0] = (40, 40, 195)
    ad_bgr = np.full_like(image, (190, 65, 180))
    ad_alpha = np.zeros((height, width), np.float32)
    ad_alpha[height // 4:3 * height // 4, width // 8:7 * width // 8] = .85
    # Source frame IDs deliberately differ from consecutive submitted-task IDs.
    # A new shot is supplied every 8 inputs; source PTS remains monotonic here.
    shot_seq = sequence // 8
    motion = None if sequence % 8 == 0 else np.array([[1., 0., 2.], [0., 1., 0.], [0., 0., 1.]])
    return ExternalProjectedFrame(
        image, 10000 + 2 * sequence, sequence * 1000. / fps, sequence, shot_seq,
        f"synthetic-main-shot-{shot_seq}", targets, parents, foreground, motion,
        sequence - 1 if sequence else None, ad_bgr, ad_alpha, foreground.astype(np.float32))


def _save_png(path, value):
    ok, encoded = cv2.imencode(".png", value)
    if not ok:
        raise RuntimeError("PNG encoding failed: " + str(path))
    encoded.tofile(path)  # Supports non-ASCII Windows paths.


def _save_review(output, phase, local_index, packet, result, composited, alpha):
    folder = output / "reviews" / phase / f"{local_index:05d}"
    folder.mkdir(parents=True, exist_ok=False)
    unprotected, _ = composite_ad(packet.frame_bgr, packet.ad_bgr, packet.ad_alpha,
                                  np.zeros_like(alpha), foreground_mask=packet.foreground_alpha)
    for name, value in (("original", packet.frame_bgr), ("unprotected", unprotected),
                        ("protected", composited), ("protection_alpha", np.rint(alpha * 255).astype(np.uint8))):
        _save_png(folder / f"{name}.png", value)
    payload = dict(frame_id=packet.frame_id, input_seq=packet.input_seq,
                   priors=packet.priors, parent_priors=packet.parent_priors,
                   width_units="full_paint_width_pixels", coordinate_system="full_input_image_pixels")
    (folder / "projected.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return folder.relative_to(output).as_posix()


def _write_html(output, report):
    cards = []
    for phase in report["phases"]:
        for record in phase["frames"]:
            folder = record.get("review")
            if folder is None:
                continue
            pictures = "".join(
                f'<figure><img src="{folder}/{name}.png" alt="{name}"><figcaption>{name}</figcaption></figure>'
                for name in ("original", "unprotected", "protected", "protection_alpha"))
            cards.append(f'<h2>{html.escape(phase["name"])} · frame {record["frame_id"]} · '
                         f'{record["supplied_parent_count"]} line(s)</h2><div class="row">{pictures}</div>'
                         f'<a href="{folder}/projected.json">External projected input</a>')
    content = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
               '<title>External projected endpoint integration</title><style>'
               'body{font:15px system-ui;margin:24px;background:#151a20;color:#e5edf5}'
               'a{color:#8fd1ff}.row{display:flex;gap:10px;overflow:auto}'
               'figure{margin:0;flex:0 0 45%;min-width:280px}img{width:100%}'
               'figcaption{padding:6px}h2{margin-top:32px}</style>'
               '<h1>外部端点 → 多线程同步分割 → 广告保护</h1>'
               '<p>合成输入；ordered → independent → ordered。相机参数不在模块内估计。'
               '图像依次为原图、仅前景保护、白线及前景保护、白线保护 alpha。'
               'CPU 合成用于说明语义，本示例不构成直播延迟测量。</p>'
               '<a href="report.json">完整逐帧报告</a>' + ''.join(cards) + '</html>')
    (output / "index.html").write_text(content, encoding="utf-8")


def run_demo(output, *, runtime="python", frames_per_phase=12, width=1920, height=1080):
    """Exercise both modes and their idle switching boundary, retaining every frame."""
    if frames_per_phase < 4 or frames_per_phase % 4:
        raise ValueError("frames_per_phase must be a positive multiple of four (at least four)")
    if width < 320 or height < 180:
        raise ValueError("Use width>=320 and height>=180")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite example output: " + str(output))
    processor = create_processor(runtime=runtime, frame_shape=(height, width, 3))
    try:
        output.mkdir(parents=True)
        report = dict(schema="projected-endpoints-integration-v1", runtime=runtime,
                      input_source="synthetic_external_projection_no_camera_estimator",
                      example_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      frame_shape=[height, width, 3], frames_per_phase=frames_per_phase,
                      timing_scope="demonstration only; not a performance benchmark", phases=[])
        sequence = 0
        for phase_name, mode in (("ordered_before", "ordered"), ("independent", "independent"),
                                 ("ordered_after", "ordered")):
            # All previous caller threads have joined. Production must stop
            # upstream admission too, so a new call cannot race this switch.
            if phase_name != "ordered_before":
                processor.set_processing_mode(mode, **({"first_input_seq": sequence} if mode == "ordered" else {}))
            phase = dict(name=phase_name, mode=mode, first_input_seq=sequence, frames=[])
            for offset in range(0, frames_per_phase, 4):
                packets = [synthetic_external_frame(sequence + index, local_index=offset + index,
                                                    shape=(height, width)) for index in range(4)]
                results, calls = run_concurrent_batch(processor, packets)
                for index, packet in enumerate(packets):
                    result = results[packet.input_seq]
                    if result.diagnostics["processing_mode"] != mode:
                        raise AssertionError("Processing mode did not match the selected phase")
                    composited, effective_ad, alpha = composite_external_ad(packet, result)
                    total_protection = np.maximum(alpha, packet.foreground_alpha)
                    expected_ad = packet.ad_alpha * (1. - total_protection)
                    np.testing.assert_array_equal(effective_ad, expected_ad)
                    np.testing.assert_array_equal(composited[total_protection == 1.],
                                                  packet.frame_bgr[total_protection == 1.])
                    regions = []
                    for region in result.regions:
                        geometry = region.protection_geometry
                        regions.append(dict(region_id=region.region_id, status=region.status, bbox=region.bbox,
                            alpha_shape=None if region.protection_alpha is None else list(region.protection_alpha.shape),
                            endpoints=None if geometry is None else [geometry.p0.tolist(), geometry.p1.tolist()],
                            widths=None if geometry is None else [geometry.width0, geometry.width1]))
                    record = dict(input_seq=packet.input_seq, frame_id=packet.frame_id, shot_seq=packet.shot_seq,
                        supplied_parent_count=len(packet.parent_priors), regions=regions,
                        ordering=result.diagnostics["ordering"], timings_ms=result.timings_ms,
                        parents=result.diagnostics["parents"], **calls[packet.input_seq])
                    # Save one checkpoint per batch after all segmentation calls
                    # have returned; the production GPU renderer is serial too.
                    if index == 0:
                        record["review"] = _save_review(output, phase_name, offset, packet, result, composited, alpha)
                    phase["frames"].append(record)
                sequence += len(packets)
            phase["snapshot"] = processor.snapshot()
            report["phases"].append(phase)
        report["assertions"] = dict(no_dropped_frames=sequence == 3 * frames_per_phase,
            caller_result_identity=True, synchronous_caller_thread=True,
            normalized_alpha_composition=True, fully_protected_original_pixels_preserved=True)
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _write_html(output, report)
        return report
    finally:
        processor.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/projected_endpoints_demo"))
    parser.add_argument("--runtime", choices=("python", "native-process"), default="python")
    parser.add_argument("--frames-per-phase", type=int, default=12)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args(argv)
    report = run_demo(args.output, runtime=args.runtime, frames_per_phase=args.frames_per_phase,
                      width=args.width, height=args.height)
    print(json.dumps(dict(output=str(args.output.resolve()), frames=3 * report["frames_per_phase"],
                          assertions=report["assertions"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":  # Required for Windows multiprocessing spawn.
    raise SystemExit(main())
