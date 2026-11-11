"""Fetch small, reproducible public calibrated samples without training a camera.

WC14 downloads its 56 MiB original archive. Optional TS-WorldCup uses HTTP
Range requests for two short sequences rather than the 587 MiB archive.
Broadcast pixels stay in ignored outputs/datasets; manifests preserve hashes,
the original homographies, and the coordinate conversion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import urllib.request
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.data.calibrated_data import (TARGET_IDS, WC14_TEMPLATE_YARDS,
    TS_WORLDCUP_TEMPLATE_YARDS, image_to_template_as_world_to_image,
    load_calibrated_manifest, target_segments_world, template_target_segments,
    template_to_world)

WC_URL = "https://nhoma.github.io/data/soccer_data.tar.gz"
WC_SHA256 = "d9cb55ce5fd1c41870c1e51c3913d3f8ca3d94d2645136f0f6cdfd8224652527"
WC_SIZE = 58_788_328
WC_IDS = (11, 23, 68, 110, 16, 56, 93, 150, 8, 38, 88, 166)
TS_URL = "https://cgv.cs.nthu.edu.tw/KpSFR_data/TS-WorldCup.zip"
TS_ARCHIVE_BYTES = 615_281_886
TS_ARCHIVE_ETAG = '"24ac74de-5e52b5a5172f8"'
TS_SEQUENCES = ("left/2014_Match_Highlights1_clip_00007-1",
                "right/2014_Match_Highlights3_clip_00013-1")
USER_AGENT = "virtualads-calibrated-roi-demo/1.0"


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def open_url(url, **kwargs):
    return urllib.request.urlopen(urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, **kwargs.pop("headers", {})}, **kwargs), timeout=40)


def ensure_wc_archive(path):
    if path.exists() and path.stat().st_size == WC_SIZE:
        if sha256(path.read_bytes()) == WC_SHA256:
            return
        raise ValueError("Existing WC14 archive has an unexpected SHA256")
    temporary = path.with_suffix(path.suffix + ".partial")
    total = 0
    with open_url(WC_URL) as response, temporary.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            total += len(chunk)
            if total > WC_SIZE:
                raise ValueError("WC14 response exceeds the pinned archive size")
            output.write(chunk)
    if total != WC_SIZE or sha256(temporary.read_bytes()) != WC_SHA256:
        raise ValueError("WC14 download does not match the pinned original archive")
    temporary.replace(path)


class RangeReader:
    """Seekable bounded HTTP reader. Never silently falls back to full download."""

    def __init__(self, url, *, maximum_bytes=80 * 1024 * 1024):
        self.url = url
        with open_url(url, method="HEAD") as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers.get("ETag")
        self.position = 0
        self.block_size = 1024 * 1024
        self.blocks = {}
        self.downloaded = 0
        self.maximum_bytes = maximum_bytes

    def seek(self, offset, whence=0):
        origin = 0 if whence == 0 else self.position if whence == 1 else self.size
        self.position = origin + offset
        if self.position < 0:
            raise ValueError("negative file offset")
        return self.position

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.position + size)
        parts = []
        while self.position < end:
            index = self.position // self.block_size
            begin = index * self.block_size
            stop = min(self.size, begin + self.block_size)
            if index not in self.blocks:
                if self.downloaded + stop - begin > self.maximum_bytes:
                    raise ValueError("TS-WorldCup selective download budget exceeded")
                headers = {"Range": f"bytes={begin}-{stop - 1}"}
                if self.etag:
                    headers["If-Range"] = self.etag
                with open_url(self.url, headers=headers) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {begin}-{stop - 1}/{self.size}":
                        raise ValueError("Server did not honor the exact HTTP Range")
                    block = response.read(stop - begin + 1)
                if len(block) != stop - begin:
                    raise ValueError("HTTP Range length mismatch")
                self.blocks[index] = block
                self.downloaded += len(block)
            count = min(end - self.position, stop - self.position)
            parts.append(self.blocks[index][self.position - begin:self.position - begin + count])
            self.position += count
        return b"".join(parts)


def base_manifest(dataset, size, source):
    return {
        "schema_version": "calibrated-roi-v1", "dataset": dataset,
        "world_coordinates": "centred 105 x 68 normalized metre chart; x length, y width, z=0",
        "target_ids": list(TARGET_IDS),
        "segments_world": target_segments_world(size).tolist(),
        "source_template": {
            "size_yards": list(size), "physical_size_metres": (np.asarray(size) * .9144).tolist(),
            "yard_to_metre": .9144, "origin": "top-left corner",
            "original_homography_direction": "image_pixels_to_yard_template",
            "template_to_normalized_world": template_to_world(size).tolist(),
            "target_segments_template_yards": template_target_segments(size).tolist(),
            "conversion": "world_to_image = inverse(template_to_normalized_world @ original_image_to_template)",
            "normalization_note": "105 x 68 is an explicit anisotropic coordinate normalization; both H and target endpoints use it. It is not a yard-to-metre conversion.",
            "target_definition": "circle radius 10 yd; penalty front 18 yd, penalty spot 12 yd; arc intersection +/-sqrt(10^2-(18-12)^2)=8 yd",
        },
        "source_url": source,
        "calibration_kind": "published_ground_plane_homography_annotation",
        "camera_intrinsics_extrinsics_available": False,
        "pixel_segmentation_ground_truth_available": False,
        "redistribution": "Original broadcast images are local download cache, not bundled repository assets; consult upstream terms for other uses.",
        "frames": [],
    }


def frame_record(image_path, homography_path, manifest_path, size, scene_id, frame_id,
                 timestamp_ms, source_url, member_image, member_homography):
    raw = image_path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {image_path}")
    original_h = (np.load(homography_path, allow_pickle=False) if homography_path.suffix == ".npy"
                  else np.loadtxt(homography_path))
    return {
        "image_path": Path(os.path.relpath(image_path, manifest_path.parent)).as_posix(),
        "image_size": list(image.shape[1::-1]), "image_sha256": sha256(raw),
        "world_to_image": image_to_template_as_world_to_image(original_h, size).tolist(),
        "original_image_to_template": np.asarray(original_h).tolist(),
        "original_homography_sha256": sha256(homography_path.read_bytes()),
        "original_homography_path": Path(os.path.relpath(homography_path, manifest_path.parent)).as_posix(),
        "scene_id": scene_id, "frame_id": int(str(frame_id).removeprefix("IMG_")),
        "source_frame_id": str(frame_id), "timestamp_ms": timestamp_ms,
        "calibration_source": "published_annotation_not_estimated_by_this_project",
        "source_url": source_url, "archive_image_member": member_image,
        "archive_homography_member": member_homography,
    }


def write_manifest(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    load_calibrated_manifest(path, verify_images=True)
    print(f"Prepared {path}: {len(data['frames'])} calibrated frames", flush=True)


def prepare_wc(cache, manifest_dir):
    archive = cache / "soccer_data.tar.gz"
    ensure_wc_archive(archive)
    images = cache / "wc14"
    images.mkdir(exist_ok=True)
    path = manifest_dir / "wc14.json"
    manifest = base_manifest("WorldCup2014-test-selected", WC14_TEMPLATE_YARDS, WC_URL)
    manifest.update({"sequence_type": "independent_static_frames", "archive_sha256": WC_SHA256,
                     "archive_bytes": WC_SIZE, "timing_source": "static_no_temporal_claim",
                     "selection": "Four examples per target across matches/viewpoints; chosen before segmentation, not an accuracy benchmark.",
                     "references": ["https://nhoma.github.io/",
                       "https://github.com/MM4SPA/tvcalib/blob/main/scripts/write_per_sample_output_from_wc14_homography.py",
                       "https://theifab.com/laws/latest/the-field-of-play/"]})
    with tarfile.open(archive) as source:
        for sample in WC_IDS:
            image_member = f"raw/test/{sample}.jpg"
            h_member = f"raw/test/{sample}.homographyMatrix"
            image_path = images / f"{sample}.jpg"
            h_path = images / f"{sample}.homographyMatrix"
            for member, destination in ((image_member, image_path), (h_member, h_path)):
                entry = source.getmember(member)
                if not entry.isfile() or entry.size > 5 * 1024 * 1024:
                    raise ValueError("Unexpected WC14 archive member")
                destination.write_bytes(source.extractfile(entry).read())
            manifest["frames"].append(frame_record(image_path, h_path, path, WC14_TEMPLATE_YARDS,
                f"wc14_test_{sample:03d}", str(sample), 0.0, WC_URL, image_member, h_member))
    write_manifest(path, manifest)
    return path


def prepare_ts(cache, manifest_dir, frames=40, replay_fps=25.0):
    path = manifest_dir / "ts_worldcup.json"
    existing_hashes = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        existing_hashes = {frame["archive_image_member"]: (
            frame["image_sha256"], frame["original_homography_sha256"])
            for frame in previous.get("frames", [])}
    manifest = base_manifest("TS-WorldCup-test-selected", TS_WORLDCUP_TEMPLATE_YARDS, TS_URL)
    manifest.update({"sequence_type": "real_contiguous_broadcast_frames", "replay_fps": replay_fps,
                     "archive_bytes": TS_ARCHIVE_BYTES, "archive_etag": TS_ARCHIVE_ETAG,
                     "download_integrity": "ZIP-member CRC plus per-image and per-homography SHA256 in this manifest; complete archive was not downloaded or hashed",
                     "timing_source": "assumed_replay_rate_original_fps_unavailable",
                     "timing_note": "Released archive has ordered frame numbers, no timestamps/fps metadata. Times are replay settings; millisecond temporal behavior depends on this assumption.",
                     "references": ["https://github.com/ericsujw/KpSFR/blob/main/dataset/DATASET.md",
                                    "https://github.com/ericsujw/KpSFR/blob/main/utils.py"],
                     "selection": "First selected contiguous frames of the first left and first right test clips; no mask-quality selection."})
    # Existing cache permits deterministic offline regeneration after first fetch.
    expected = []
    for sequence in TS_SEQUENCES:
        for index in range(1, frames + 1):
            base = f"IMG_{index:03d}"
            image_member = f"TS-WorldCup/Dataset/80_95/{sequence}/{base}.jpg"
            h_member = f"TS-WorldCup/Annotations/80_95/{sequence}/{base}_homography.npy"
            image_path = cache / "ts_worldcup" / sequence / (base + ".jpg")
            h_path = image_path.with_name(base + "_homography.npy")
            expected.append((sequence, index, image_member, h_member, image_path, h_path))
    reader = None
    source = None
    try:
        for sequence, index, image_member, h_member, image_path, h_path in expected:
            image_path.parent.mkdir(parents=True, exist_ok=True)
            for member, destination in ((image_member, image_path), (h_member, h_path)):
                if not destination.exists():
                    if source is None:
                        reader = RangeReader(TS_URL)
                        if reader.size != TS_ARCHIVE_BYTES or reader.etag != TS_ARCHIVE_ETAG:
                            raise ValueError("TS-WorldCup archive changed; review the new upstream release before fetching")
                        source = zipfile.ZipFile(reader)
                    entry = source.getinfo(member)
                    if entry.file_size > 5 * 1024 * 1024:
                        raise ValueError("Unexpected TS-WorldCup archive member")
                    destination.write_bytes(source.read(entry))
            scene_id = "tswc_" + sequence.replace("/", "_")
            record = frame_record(image_path, h_path, path, TS_WORLDCUP_TEMPLATE_YARDS,
                scene_id, f"IMG_{index:03d}", (index - 1) * 1000.0 / replay_fps,
                TS_URL, image_member, h_member)
            expected_hashes = existing_hashes.get(image_member)
            if expected_hashes and expected_hashes != (record["image_sha256"], record["original_homography_sha256"]):
                raise ValueError(f"TS-WorldCup member differs from the recorded sample hashes: {image_member}")
            manifest["frames"].append(record)
    finally:
        if source is not None:
            source.close()
    if reader:
        print(f"TS-WorldCup selective HTTP download: {reader.downloaded:,} of {reader.size:,} bytes", flush=True)
    write_manifest(path, manifest)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("wc14", "ts-worldcup", "all"), default="all")
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs/datasets")
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "data/calibrated_demo")
    parser.add_argument("--frames", type=int, default=40, help="consecutive frames per TS-WorldCup clip (1..60)")
    parser.add_argument("--replay-fps", type=float, default=25.0, help="explicit replay timing assumption, not original fps")
    args = parser.parse_args()
    if not 1 <= args.frames <= 60 or not np.isfinite(args.replay_fps) or args.replay_fps <= 0:
        parser.error("frames must be 1..60 and replay-fps must be finite and positive")
    args.cache = args.cache.resolve()
    args.manifest_dir = args.manifest_dir.resolve()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.dataset in ("wc14", "all"):
        prepare_wc(args.cache, args.manifest_dir)
    if args.dataset in ("ts-worldcup", "all"):
        prepare_ts(args.cache, args.manifest_dir, args.frames, args.replay_fps)


if __name__ == "__main__":
    main()
