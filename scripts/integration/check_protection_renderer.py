"""Verify normalized protection through the real CUDA ImageRenderer endpoint.

Use PASTE_GPU_PYTHON when set; otherwise the workspace's
env/paste_gpu_performance/Scripts/python.exe. This is a finite correctness check;
--repeats 30 --warmup 5 optionally measures the complete ready-NumPy compositor
call for three saved alpha variants. Alpha/geometry production is not timed.
The explicitly synthetic owner uses identity blur
to isolate protection blending; production must keep its own camera/blur laws.
Optional --input-npz accepts frame_bgr, protection_alpha and foreground_alpha
to pass a saved real segmentation result through the same renderer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.evaluation.compositing import composite_reference  # noqa: E402
from white_line.protection_compositing import (  # noqa: E402
    attach_protection, compose_protection_alpha,
    make_protection_renderer, render_with_protection,
)


class SyntheticIdentityOwner:
    """Acceptance fixture only; not a production camera/motion/blur model."""
    gaussian_kernel_cache_version = "protection-correctness-identity-v1"

    def compute_camera_motion_rate(self, poses):
        return 0.

    def motion_rate_to_sigma(self, motion_rate):
        return 1.

    def create_gaussian_kernel(self, sigma):
        return np.ones((1, 1), np.float32)


def _fixture(step):
    height, width = 96, 160
    yy, xx = np.indices((height, width))
    frame = np.stack((35 + xx % 30, 60 + yy % 40, 25 + (xx + yy) % 35), axis=-1).astype(np.uint8)
    # White paint has a genuine dirt/grass gap. A complete protection band must
    # preserve that original colour as well as the remaining white pixels.
    center = 75 + step % 4
    frame[15:82, center - 2:center + 3] = [215, 220, 225]
    frame[42:52, center - 2:center + 3] = [65, 97, 80]
    alpha = np.zeros((70, 13), np.float32)
    alpha[:, 3:10] = 1.
    alpha[:, 2], alpha[:, 10] = .75, .75
    alpha[:, 1], alpha[:, 11] = .25, .25
    region = {"bbox": (center - 6, 13, center + 7, 83), "protection_alpha": alpha}
    foreground = np.zeros((22, 28), np.float32)
    foreground[2:20, 2:26] = 1.
    foreground[1:21, 1] = .5
    foreground_box = (center - 14, 28, center + 14, 50)
    x0, y0, x1, y1 = foreground_box
    frame[y0:y1, x0:x1][foreground == 1.] = [180, 45, 35]
    return frame, [region], [{"bbox": foreground_box, "mask": foreground}]


def _data_and_ad(frame, ad_bgr=None, ad_alpha=None):
    height, width = frame.shape[:2]
    material = np.zeros((height, width, 4), np.float32)
    if ad_bgr is None:
        material[..., :3] = [210, 70, 160]
    else:
        if ad_bgr.shape != frame.shape or not np.isfinite(ad_bgr).all() or np.any((ad_bgr < 0) | (ad_bgr > 255)):
            raise ValueError("ad_bgr must match frame HxWx3 with finite [0,255] colours")
        material[..., :3] = ad_bgr
    if ad_alpha is None:
        material[..., 3] = 255
    else:
        if ad_alpha.shape != frame.shape[:2] or not np.isfinite(ad_alpha).all() or np.any((ad_alpha < 0) | (ad_alpha > 1)):
            raise ValueError("ad_alpha must match frame HxW and be finite [0,1]")
        material[..., 3] = ad_alpha * 255.
    data = {
        "K": np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], np.float32),
        "w2c": np.eye(4, dtype=np.float32), "dist_coeffs": np.zeros(5, np.float32),
        "frame_id": 0, "imgs_raw_version": 0,
        "ad_params_1": [dict(ad_placement_id="check", ad_id=1, bbox=(0, 0, width, height),
                             m_inv=np.eye(3, dtype=np.float32), transparency=1.)],
    }
    return data, {("check", 1): material}


def _check(renderer, frame, regions, foreground, frame_id, label, *, ad_bgr=None, ad_alpha=None):
    import torch
    data, materials = _data_and_ad(frame, ad_bgr, ad_alpha)
    data["frame_id"] = frame_id
    # A separate unprotected call keeps the renderer's actual sampling/alpha
    # semantics as oracle. Intermediate uint8 quantization permits at most one
    # intensity unit at fractional protection; 0/1 protection remains exact.
    unprotected = renderer.render_img(data, frame, materials)
    data["frame_id"] = frame_id + 1
    # Exercise existing business foreground as well as appended protection.
    # The original dictionary's mask entry must survive attach_protection.
    data["mask_coor_list"] = foreground[:1]
    extra_foreground = foreground[1:]
    actual = render_with_protection(renderer, data, frame, materials, regions,
                                    foreground_items=extra_foreground)
    prepared = attach_protection(data, regions, foreground_items=extra_foreground)
    expected_alpha = compose_protection_alpha(frame.shape, prepared["mask_coor_list"])
    reference = composite_reference(frame, unprotected, expected_alpha)
    error = np.abs(actual.astype(np.int16) - reference.astype(np.int16))
    if error.max(initial=0) > 1:
        raise AssertionError(f"{label}: final CUDA composite differs by >1 intensity unit")
    for value, expected in ((1., frame), (0., unprotected)):
        selected = expected_alpha == value
        if not np.array_equal(actual[selected], expected[selected]):
            raise AssertionError(f"{label}: alpha={value} does not preserve the expected pixels exactly")
    # Public builder roundtrip independently verifies no second feather or
    # binary quantization. Rebuilding uses the same serial worker stream.
    actual_alpha = renderer.mask_builder.build(prepared["mask_coor_list"],
        height=frame.shape[0], width=frame.shape[1], device=torch.device("cuda:0"))
    gpu_alpha = actual_alpha.detach().cpu().numpy()
    if not np.array_equal(gpu_alpha, expected_alpha):
        raise AssertionError(f"{label}: GPU max-union changed normalized protection")
    if not np.any(unprotected != frame):
        raise AssertionError(f"{label}: advertisement never reached the output")
    row = dict(case=label, shape=list(frame.shape), max_final_uint8_difference=int(error.max(initial=0)),
               changed_channels_vs_quantized_reference=int(np.count_nonzero(error)),
               gpu_alpha_exact=True, full_protection_pixels=int(np.count_nonzero(expected_alpha == 1)),
               fractional_protection_pixels=int(np.count_nonzero((expected_alpha > 0) & (expected_alpha < 1))),
               full_protection_original_pixels_exact=True, zero_protection_ad_pixels_exact=True,
               ad_changes_output=True, mask_radius=int(renderer.mask_builder.radius),
               execution=list(renderer.last_execution))
    return row, dict(frame_bgr=frame, protection_alpha=expected_alpha,
                     unprotected_bgr=unprotected, protected_bgr=actual, reference_bgr=reference)


def _time_variants(renderer, frame, alphas, foreground, *, repeats, warmup,
                   ad_bgr=None, ad_alpha=None, start_frame_id=100):
    """Balanced serial complete-call timing with mutable per-frame inputs."""
    methods = tuple(alphas)
    data, materials = _data_and_ad(frame, ad_bgr, ad_alpha)
    data["mask_coor_list"] = foreground
    working_frame = frame.copy()
    height, width = frame.shape[:2]
    box = (0, 0, width, height)
    # Retain allocations but update actual values on each logical frame. Every
    # method receives that round's same original/ad inputs. These probes are
    # outside timing and are not segmentation-quality evaluation samples.
    working = {name: np.asarray(alpha, dtype=np.float32).copy() for name, alpha in alphas.items()}
    probe_indices = {}
    for name, alpha in working.items():
        candidates = np.flatnonzero((alpha > 0) & (alpha < 1))
        if not len(candidates):
            candidates = np.flatnonzero(alpha > 0)
        probe_indices[name] = int(candidates[0]) if len(candidates) else 0
    samples = {name: [] for name in methods}
    frame_id = start_frame_id
    checksum = 0
    for iteration in range(warmup + repeats):
        working_frame[0, 0, 0] = (int(frame[0, 0, 0]) + iteration % 2) % 256
        for name in methods:
            index = probe_indices[name]
            original = float(alphas[name].flat[index])
            delta = .005 if original < .99 else -.005
            working[name].flat[index] = original + delta * (iteration % 2)
        order = methods[iteration % len(methods):] + methods[:iteration % len(methods)]
        for name in order:
            data["frame_id"] = frame_id
            frame_id += 1
            regions = [dict(bbox=box, protection_alpha=working[name])]
            started = perf_counter()
            output = render_with_protection(renderer, data, working_frame, materials, regions)
            elapsed_ms = (perf_counter() - started) * 1000.
            checksum += int(output[0, 0, 0])
            if iteration >= warmup:
                samples[name].append(elapsed_ms)
    statistics = {}
    for name, values in samples.items():
        statistics[name] = dict(samples=len(values), mean_ms=float(np.mean(values)),
            p95_ms=float(np.percentile(values, 95)), median_ms=float(np.median(values)),
            min_ms=float(np.min(values)), max_ms=float(np.max(values)), samples_ms=values)
    return dict(scope="render_with_protection -> ImageRenderer.render_img -> ready independent NumPy uint8",
        includes=["attach/validation/alpha copies", "shared camera/mask/background preparation",
                  "CPU-to-GPU uploads", "GPU advertisement rendering and protection union",
                  "synchronized independent NumPy output"],
        excludes=["geometry/alpha production", "video decode/encode", "NPZ loading",
                  "prepared ad creation", "input mutation probes"],
        shape=list(frame.shape), batch=1, slots=1, mask_radius=0,
        protection_layout="saved full-frame alpha as one bbox, plus optional full-frame foreground; not three local ROI uploads",
        ad="saved prepared ad_bgr/ad_alpha" if ad_bgr is not None else "synthetic full-frame opaque colour",
        owner_callbacks="synthetic identity blur; production Gaussian/motion callbacks not timed",
        method_order="rotating balanced serial order", warmup_per_method=warmup,
        measured_per_method=repeats, mutable_input_probe=True,
        inputs_updated="same original/ad for all methods each round; original and alpha values change every round",
        statistics=statistics, output_consumption_checksum=checksum,
        limitation="Compositing-only cost on this fixture; not CPU segmentation + GPU end-to-end latency. "
                   "Full-frame saved alpha upload differs from production per-region ROI upload. "
                   "Do not add independently measured process means and call the sum an end-to-end measurement.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-npz", type=Path)
    parser.add_argument("--repeats", type=int, default=0,
                        help="Optional complete GPU compositor timing repeats per saved alpha method")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 0 or args.warmup < 0:
        parser.error("repeats and warmup must be nonnegative")
    if args.repeats and args.input_npz is None:
        parser.error("timing requires --input-npz with all three saved alpha variants")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite check output: {args.output}")
    import torch
    import virtualads
    from virtualads import RenderOptions
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; use PASTE_GPU_PYTHON or env/paste_gpu_performance")
    rows = []
    held = None
    last_arrays = None
    timing = None
    renderer = make_protection_renderer(SyntheticIdentityOwner(),
        RenderOptions(frame_layout="HWC", ad_layout="HWC", batch_chunk_size=0), device="cuda:0")
    try:
        for step in range(4):
            frame, regions, foreground = _fixture(step)
            row, arrays = _check(renderer, frame, regions, foreground, step * 2, f"synthetic_dynamic_{step}")
            rows.append(row)
            last_arrays = arrays
            if held is not None and not np.array_equal(held[0], held[1]):
                raise AssertionError("Renderer reused a previously returned output")
            held = (arrays["protected_bgr"], arrays["protected_bgr"].copy())
        if args.input_npz is not None:
            with np.load(args.input_npz, allow_pickle=False) as source:
                frame = source["frame_bgr"].copy()
                alpha = source["protection_alpha"].copy()
                foreground_alpha = source["foreground_alpha"].copy() if "foreground_alpha" in source else None
                ad_bgr = source["ad_bgr"].copy() if "ad_bgr" in source else None
                ad_alpha = source["ad_alpha"].copy() if "ad_alpha" in source else None
                alphas = {"stable_protection": alpha}
                for name, key in (("visible_baseline", "visible_baseline_alpha"),
                                  ("raw_projection", "raw_protection_alpha")):
                    if key in source:
                        alphas[name] = source[key].copy()
            if args.repeats and len(alphas) != 3:
                raise ValueError("timing NPZ requires visible_baseline_alpha, raw_protection_alpha, protection_alpha")
            height, width = frame.shape[:2]
            box = (0, 0, width, height)
            foreground = [] if foreground_alpha is None else [dict(bbox=box, mask=foreground_alpha)]
            ordered = {name: alphas[name] for name in ("visible_baseline", "raw_projection", "stable_protection") if name in alphas}
            for index, (name, values) in enumerate(ordered.items()):
                regions = [dict(bbox=box, protection_alpha=values)]
                row, last_arrays = _check(renderer, frame, regions, foreground, 8 + index * 2,
                    "provided_" + name, ad_bgr=ad_bgr, ad_alpha=ad_alpha)
                rows.append(row)
            if args.repeats:
                timing = _time_variants(renderer, frame, ordered, foreground, repeats=args.repeats,
                    warmup=args.warmup, ad_bgr=ad_bgr, ad_alpha=ad_alpha)
        retained_before_close = renderer.mask_builder.cache_info()
    finally:
        renderer.close()
    if held is not None and not np.array_equal(held[0], held[1]):
        raise AssertionError("Closing renderer changed an independently owned output")
    runtime_root = Path(virtualads.__file__).resolve().parent.parent
    git_commit = subprocess.run(["git", "-C", str(runtime_root), "rev-parse", "HEAD"],
        text=True, capture_output=True, check=True).stdout.strip()
    compositor_source = Path(sys.modules[make_protection_renderer.__module__].__file__).resolve()
    files = [Path(__file__), compositor_source,
             runtime_root / "virtualads/paste_renderer.py",
             runtime_root / "virtualads/paste_shared_mask.py",
             runtime_root / "virtualads/paste_gpu_batch.py"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arrays_path = args.output.with_suffix(".npz")
    if arrays_path.exists():
        raise FileExistsError(f"Refusing to overwrite arrays: {arrays_path}")
    np.savez_compressed(arrays_path, **last_arrays)
    report = dict(schema="white-line-protection-renderer-check-v2", passed=True,
        purpose="finite real-CUDA compositing correctness with optional complete compositor timing",
        python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), renderer_module=str(virtualads.__file__),
        renderer_commit=git_commit, public_entry="virtualads.ImageRenderer.render_img",
        owner_callbacks="synthetic identity blur only; not production callbacks",
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        input_npz=None if args.input_npz is None else str(args.input_npz.resolve()),
        arrays_file=arrays_path.name, checked_calls=len(rows) * 2, rows=rows,
        compositor_timing=timing,
        output_ownership_verified=True, mask_cache_before_close=retained_before_close,
        mask_cache_after_close=renderer.mask_builder.cache_info(),
        limitation="Fractional-alpha CPU reference starts from quantized unprotected render: tolerance 1/255. "
                   "Alpha union and fully protected/unprotected output pixels are exact. "
                   "This does not validate real camera models, live video latency or segmentation quality.")
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"passed": True, "cases": len(rows), "gpu": report["gpu"], "report": str(args.output)}))


if __name__ == "__main__":
    main()
