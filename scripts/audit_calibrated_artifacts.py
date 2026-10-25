"""Validate saved full-frame/ROI coordinates, masks, links and replay videos."""
from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGION_IDS = ["center_midline", "left_penalty_front", "right_penalty_front"]


def _read(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot decode: {path}")
    return image


def _binary(mask, shape, label):
    if mask.shape != shape or mask.dtype != np.uint8 or not np.all((mask == 0) | (mask == 255)):
        raise ValueError(f"Invalid binary mask: {label}")


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = []

    def handle_starttag(self, tag, attrs):
        self.values.extend(value for name, value in attrs if name in ("src", "href") and value)


def audit(output):
    output = Path(output).resolve()
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    hashes = report["source_sha256"]
    for relative, expected in hashes.items():
        path = (PROJECT_ROOT / relative).resolve()
        if PROJECT_ROOT not in path.parents:
            raise ValueError(f"Source path escapes project: {relative}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source changed after replay: {relative}")
    if report["frame_count"] != len(report["frames"]):
        raise ValueError("Frame count differs from records")
    crop_count, outside_count, total_visible = 0, 0, 0
    for frame in report["frames"]:
        if [region["region_id"] for region in frame["regions"]] != REGION_IDS:
            raise ValueError("Missing, duplicated or reordered stable target IDs")
        original = _read(output / frame["artifacts"]["input"])
        if list(original.shape[1::-1]) != frame["processed_image_size"]:
            raise ValueError("Processed image dimensions differ")
        composed = _read(output / frame["artifacts"]["full_mask"])
        _binary(composed, original.shape[:2], "full frame")
        expected_full = np.zeros(original.shape[:2], np.uint8)
        for region in frame["regions"]:
            if region["bbox"] is None:
                outside_count += 1
                if region["artifacts"] or region["visible_pixels"]:
                    raise ValueError("Unavailable region must have no crop artifacts or visible pixels")
                continue
            crop_count += 1
            x0, y0, x1, y1 = region["bbox"]
            if not (0 <= x0 < x1 <= original.shape[1] and 0 <= y0 < y1 <= original.shape[0]):
                raise ValueError("bbox must be clipped exclusive xyxy full-frame coordinates")
            crop = _read(output / region["artifacts"]["input"])
            if not np.array_equal(crop, original[y0:y1, x0:x1]):
                raise ValueError("ROI input pixels disagree with the full-frame crop")
            mask = _read(output / region["artifacts"]["visible_mask"])
            band = _read(output / region["artifacts"]["geometry_band"])
            _binary(mask, crop.shape[:2], "visible")
            _binary(band, crop.shape[:2], "geometry")
            for name in ("target_extent", "search_band", "weak_v3_auto_mask"):
                if name in region["artifacts"]:
                    extra = _read(output / region["artifacts"][name])
                    _binary(extra, crop.shape[:2], name)
                    if name == "target_extent" and np.any((mask != 0) & (extra == 0)):
                        raise ValueError("Visible pixels escaped the finite target extent")
            confidence = _read(output / region["artifacts"]["confidence_u16"])
            if confidence.dtype != np.uint16 or confidence.shape != mask.shape:
                raise ValueError("Confidence must be ROI-local uint16 PNG")
            pixels = int(np.count_nonzero(mask))
            if pixels != region["visible_pixels"]:
                raise ValueError("Visible pixel count differs from saved mask")
            total_visible += pixels
            np.maximum(expected_full[y0:y1, x0:x1], mask, out=expected_full[y0:y1, x0:x1])
        if not np.array_equal(composed, expected_full):
            raise ValueError("Composed full mask differs from the union of bbox-local masks")
        frame_json = output / "frames" / f'{frame["sequence_index"]:05d}' / "result.json"
        if json.loads(frame_json.read_text(encoding="utf-8")) != frame:
            raise ValueError("Per-frame JSON disagrees with the aggregate report")
    links = _Links()
    links.feed((output / "index.html").read_text(encoding="utf-8"))
    local_links = set()
    for value in links.values:
        url = urlparse(value)
        if url.scheme or url.netloc or not url.path:
            continue
        target = (output / unquote(url.path)).resolve()
        if output not in target.parents or not target.is_file():
            raise ValueError(f"Broken or external local HTML dependency: {value}")
        local_links.add(target)
    video_path = output / "overview.mp4"
    decoded_frames, video_shape = 0, None
    if video_path.is_file():
        video = cv2.VideoCapture(str(video_path))
        try:
            if not video.isOpened():
                raise ValueError("Cannot open overview video")
            while True:
                success, image = video.read()
                if not success:
                    break
                if video_shape is None:
                    video_shape = image.shape
                if image.shape != video_shape:
                    raise ValueError("Overview video changed dimensions")
                decoded_frames += 1
        finally:
            video.release()
        if decoded_frames != report["frame_count"]:
            raise ValueError("Decoded overview video frame count differs")
    result = {"status": "passed", "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
              "source_files": len(hashes), "frames": report["frame_count"], "active_crops": crop_count,
              "unavailable_targets": outside_count, "visible_pixels_across_frames": total_visible,
              "local_html_links": len(local_links), "decoded_video_frames": decoded_frames,
              "video_shape": video_shape,
              "checks": ["source SHA-256", "stable three-target IDs", "exclusive full-frame ROI bounds",
                         "exact source crop pixels", "binary masks and uint16 confidence",
                         "finite target extent", "full mask equals ROI union", "per-frame JSON identity",
                         "local HTML dependencies", "full video decode and frame count"]}
    (output / "artifact_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for output in args.outputs:
        print(json.dumps({"output": str(output), **audit(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
