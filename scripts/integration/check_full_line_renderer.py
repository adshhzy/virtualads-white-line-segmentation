"""Check saved full-line alpha through the real CUDA ImageRenderer.

First use the CPU vision environment to export one harness checkpoint:
  --prepare-checkpoint outputs/.../frames/00018 --output outputs/.../gpu_input.npz
Then use PASTE_GPU_PYTHON, or ../env/paste_gpu_performance/Scripts/python.exe:
  --input-npz outputs/.../gpu_input.npz --output outputs/.../gpu_check.json
  --repeats 30 --warmup 6

The CUDA path needs NumPy/Torch/VirtualAds, not OpenCV. It reuses the existing
real-renderer correctness and complete-call timing helpers without changing
their behavior. Prepared-ad compositing cost excludes alpha production and is
not live end-to-end latency. Output visualization arrays are saved as NPZ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.integration.check_protection_renderer import (  # noqa: E402
    SyntheticIdentityOwner, _check, _time_variants,
)
from white_line.protection_compositing import make_protection_renderer  # noqa: E402


# Report names are explicit; protection_v1 is the harness's frozen baseline.
METHOD_KEYS = {
    "baseline_protection": "alpha__protection_v1",
    "full_parent": "alpha__full_parent",
    "child_only": "alpha__child_only",
}
REQUIRED_ARRAYS = ("frame_bgr", "ad_bgr", "ad_alpha", "foreground_alpha", *METHOD_KEYS.values())


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_info(array):
    return dict(shape=list(array.shape), dtype=str(array.dtype),
                sha256=hashlib.sha256(array.tobytes(order="C")).hexdigest())


def _validate_arrays(arrays):
    missing = [key for key in REQUIRED_ARRAYS if key not in arrays]
    if missing:
        raise ValueError("Missing saved checkpoint arrays: " + ", ".join(missing))
    frame = arrays["frame_bgr"]
    if (frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3
            or min(frame.shape[:2]) < 1):
        raise ValueError("frame_bgr must be a nonempty uint8 HxWx3 array")
    ad = arrays["ad_bgr"]
    if (ad.shape != frame.shape or ad.dtype not in (np.uint8, np.float32)
            or not np.isfinite(ad).all() or np.any((ad < 0) | (ad > 255))):
        raise ValueError("ad_bgr must match the frame with finite uint8/float32 [0,255] colours")
    for key in ("ad_alpha", "foreground_alpha", *METHOD_KEYS.values()):
        alpha = arrays[key]
        if (alpha.dtype != np.float32 or alpha.shape != frame.shape[:2]
                or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1))):
            raise ValueError(f"{key} must be a float32 full-frame alpha in [0,1]")


def _read_manifest(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Source manifest must be a JSON object")
    return value


def _load_input(path, source_manifest=None):
    path = Path(path).resolve()
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in REQUIRED_ARRAYS if key in source}
        embedded = None
        if "source_manifest_json" in source:
            value = source["source_manifest_json"]
            if value.ndim != 0 or value.dtype.kind not in "US":
                raise ValueError("source_manifest_json must be a scalar JSON string")
            embedded = json.loads(str(value.item()))
            if not isinstance(embedded, dict):
                raise ValueError("Embedded source manifest must be a JSON object")
    _validate_arrays(arrays)
    external = None if source_manifest is None else _read_manifest(source_manifest)
    if embedded is not None and external is not None and embedded != external:
        raise ValueError("Embedded and external source manifests disagree")
    manifest = embedded if embedded is not None else external
    verified, missing = [], []
    if manifest is not None:
        expected = manifest.get("decoded_bgr_sha256")
        if expected is not None and expected != _array_info(arrays["frame_bgr"])["sha256"]:
            raise ValueError("Saved frame does not match source decoded BGR hash")
        for item in manifest.get("source_files", []):
            source_path = Path(item["path"])
            if source_path.is_file():
                if _sha256(source_path) != item["sha256"]:
                    raise ValueError(f"Source checkpoint changed: {source_path}")
                verified.append(str(source_path.resolve()))
            else:
                missing.append(str(source_path))
    provenance = dict(input_npz=str(path), input_npz_sha256=_sha256(path),
        arrays={key: _array_info(value) for key, value in arrays.items()},
        source_manifest=manifest, verified_source_files=verified,
        unavailable_source_files=missing,
        source_manifest_path=None if source_manifest is None else str(Path(source_manifest).resolve()),
        source_manifest_sha256=None if source_manifest is None else _sha256(source_manifest))
    return arrays, provenance


def prepare_checkpoint(checkpoint, output):
    """CPU-only PNG decode/export; does not initialize Torch or the GPU renderer."""
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.suffix.lower() != ".npz":
        raise ValueError("Prepared checkpoint output must end in .npz")
    manifest_path = output.with_suffix(".provenance.json")
    for path in (output, manifest_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    source_paths = [checkpoint / name for name in ("input.png", "arrays.npz", "result.json")]
    record = _read_manifest(source_paths[2])
    if record.get("phase") != "live":
        raise ValueError("GPU comparison requires a saved live checkpoint, not warmup")
    source_hashes = {path.name: _sha256(path) for path in source_paths}
    for field, name in (("npz_sha256", "arrays.npz"), ("input_png_sha256", "input.png")):
        if record.get(field) != source_hashes[name]:
            raise ValueError(f"Checkpoint {field} does not match its saved artifact")
    # Deliberately absent from the CUDA run path; do not install cv2 there.
    import cv2
    frame = cv2.imdecode(np.fromfile(source_paths[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Cannot decode checkpoint input.png")
    decoded = _array_info(frame)["sha256"]
    if decoded != record.get("decoded_bgr_sha256"):
        raise ValueError("Decoded checkpoint image disagrees with result.json")
    with np.load(source_paths[1], allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in REQUIRED_ARRAYS if key != "frame_bgr" and key in source}
    arrays["frame_bgr"] = frame
    _validate_arrays(arrays)
    manifest = dict(schema="full-line-gpu-checkpoint-export-v1", checkpoint=str(checkpoint),
        frame_index=record.get("index"), frame_id=record.get("frame_id"),
        scene_id=record.get("scene_id"), phase=record["phase"], decoded_bgr_sha256=decoded,
        method_keys=METHOD_KEYS,
        source_files=[dict(path=str(path), sha256=source_hashes[path.name]) for path in source_paths],
        exporter=dict(path=str(Path(__file__).resolve()), sha256=_sha256(__file__)))
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    np.savez_compressed(output, **arrays, source_manifest_json=np.asarray(text))
    manifest_path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return dict(input_npz=str(output), sha256=_sha256(output), source_manifest=str(manifest_path))


def _git_metadata(directory):
    values = {}
    for key, command in (("commit", ["rev-parse", "HEAD"]),
                         ("status", ["status", "--porcelain"])):
        result = subprocess.run(["git", "-C", str(directory), *command],
                                text=True, capture_output=True, check=False)
        values[key] = result.stdout.strip() if result.returncode == 0 else None
    return values


def check_input(input_npz, output, *, repeats=0, warmup=6, source_manifest=None):
    """Run real-CUDA checks; timing covers only the complete compositor call."""
    if repeats < 0 or warmup < 0 or (repeats and (repeats % 3 or warmup % 3)):
        raise ValueError("Timing repeats/warmup must be nonnegative multiples of three for balanced order")
    output = Path(output).resolve()
    if output.suffix.lower() != ".json":
        raise ValueError("GPU check output must end in .json")
    arrays_path = output.with_suffix(".npz")
    for path in (output, arrays_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    saved, provenance = _load_input(input_npz, source_manifest)
    frame, ad_bgr, ad_alpha = (saved[key] for key in ("frame_bgr", "ad_bgr", "ad_alpha"))
    alphas = {name: saved[key] for name, key in METHOD_KEYS.items()}
    box = (0, 0, frame.shape[1], frame.shape[0])
    foreground = [dict(bbox=box, mask=saved["foreground_alpha"])]
    import torch
    import virtualads
    from virtualads import RenderOptions
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required: use PASTE_GPU_PYTHON or ../env/paste_gpu_performance/Scripts/python.exe")
    rows, held = [], []
    visualization = {key: saved[key] for key in ("frame_bgr", "ad_bgr", "ad_alpha", "foreground_alpha")}
    timing = None
    renderer = make_protection_renderer(SyntheticIdentityOwner(),
        RenderOptions(frame_layout="HWC", ad_layout="HWC", batch_chunk_size=0), device="cuda:0")
    try:
        for index, (name, alpha) in enumerate(alphas.items()):
            row, checked = _check(renderer, frame, [dict(bbox=box, protection_alpha=alpha)],
                foreground, 2 * index, name, ad_bgr=ad_bgr, ad_alpha=ad_alpha)
            row.update(method=name, input_alpha_key=METHOD_KEYS[name])
            rows.append(row)
            if "unprotected_bgr" in visualization and not np.array_equal(
                    visualization["unprotected_bgr"], checked["unprotected_bgr"]):
                raise AssertionError("Methods did not receive the same unprotected advertisement render")
            visualization["unprotected_bgr"] = checked["unprotected_bgr"]
            visualization["alpha__" + name] = alpha
            visualization["union_alpha__" + name] = checked["protection_alpha"]
            visualization["composite__" + name] = checked["protected_bgr"]
            visualization["reference__" + name] = checked["reference_bgr"]
            held.append((checked["protected_bgr"], checked["protected_bgr"].copy()))
        if repeats:
            timing = _time_variants(renderer, frame, alphas, foreground, repeats=repeats,
                warmup=warmup, ad_bgr=ad_bgr, ad_alpha=ad_alpha)
        retained = renderer.mask_builder.cache_info()
    finally:
        renderer.close()
    if any(not np.array_equal(value, snapshot) for value, snapshot in held):
        raise AssertionError("A subsequent render or close changed a held independent NumPy output")
    runtime_package = Path(virtualads.__file__).resolve().parent
    compositor_source = Path(sys.modules[make_protection_renderer.__module__].__file__).resolve()
    source_files = [Path(__file__).resolve(), ROOT / "scripts/integration/check_protection_renderer.py",
                    compositor_source, *sorted(runtime_package.rglob("*.py"))]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(arrays_path, **visualization)
    report = dict(schema="full-line-protection-real-renderer-check-v1", passed=True,
        purpose="same original and prepared ad, three saved full-line protection alphas, real CUDA compositor",
        methods=list(METHOD_KEYS), method_input_keys=METHOD_KEYS, provenance=provenance,
        python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), renderer_module=str(virtualads.__file__),
        renderer_version=virtualads.RENDERER_VERSION,
        renderer_git=_git_metadata(runtime_package.parent),
        source_sha256={str(path): _sha256(path) for path in source_files},
        public_entry="virtualads.ImageRenderer.render_img", mask_radius=0,
        owner_callbacks="synthetic identity blur only; not production camera/motion callbacks",
        correctness_render_calls=2 * len(rows), rows=rows, compositor_timing=timing,
        timed_render_calls=0 if not repeats else (warmup + repeats) * len(METHOD_KEYS),
        same_original_and_prepared_ad_verified=True, output_ownership_verified=True,
        mask_cache_before_close=retained, mask_cache_after_close=renderer.mask_builder.cache_info(),
        arrays_file=arrays_path.name, arrays_sha256=_sha256(arrays_path),
        visualization_format="NPZ full-frame BGR composites and alpha for all three methods; no cv2 in CUDA path",
        limitation="Only compositor cost, including attach/validation/uploads and ready independent NumPy output. "
            "Alpha production, LSD, motion, decoding/encoding and real camera callbacks are excluded. "
            "Do not add independently measured CPU and GPU means and call the sum end-to-end latency. "
            "Saved full-frame alpha uploads differ from production local ROI uploads. "
            "Fractional protection permits <=1/255 difference from the quantized unprotected oracle; "
            "alpha union and fully protected/unprotected pixels must match exactly.")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-checkpoint", type=Path, help="CPU vision environment: export one saved live checkpoint")
    mode.add_argument("--input-npz", type=Path, help="CUDA environment: exported same-frame/ad/alpha fixture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=6)
    args = parser.parse_args()
    if args.prepare_checkpoint is not None:
        if args.repeats or args.source_manifest is not None:
            parser.error("Prepare mode does not accept timing or external source manifests")
        print(json.dumps(prepare_checkpoint(args.prepare_checkpoint, args.output)))
    else:
        report = check_input(args.input_npz, args.output, repeats=args.repeats,
                             warmup=args.warmup, source_manifest=args.source_manifest)
        print(json.dumps(dict(passed=True, methods=report["methods"], gpu=report["gpu"], report=str(args.output))))


if __name__ == "__main__":
    main()
