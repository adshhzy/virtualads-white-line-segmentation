"""CPU fixture/provenance tests; these do not claim real CUDA correctness."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from scripts.integration.check_full_line_renderer import METHOD_KEYS, _load_input, check_input, prepare_checkpoint


class FullLineRendererInputTests(unittest.TestCase):
    def checkpoint(self, directory):
        folder = Path(directory) / "frames" / "00018"
        folder.mkdir(parents=True)
        frame = np.full((30, 40, 3), [30, 80, 45], np.uint8)
        arrays = dict(ad_bgr=np.full_like(frame, [200, 80, 190]),
                      ad_alpha=np.full(frame.shape[:2], .7, np.float32),
                      foreground_alpha=np.zeros(frame.shape[:2], np.float32))
        for index, key in enumerate(METHOD_KEYS.values()):
            alpha = np.zeros(frame.shape[:2], np.float32)
            alpha[:, 15:18 + index] = .25 * (index + 1)
            arrays[key] = alpha
        cv2.imwrite(str(folder / "input.png"), frame)
        np.savez_compressed(folder / "arrays.npz", **arrays)
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        record = dict(phase="live", index=18, frame_id=18, scene_id="test",
                      decoded_bgr_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                      npz_sha256=digest(folder / "arrays.npz"),
                      input_png_sha256=digest(folder / "input.png"))
        (folder / "result.json").write_text(json.dumps(record), encoding="utf-8")
        return folder, frame, arrays

    def test_export_preserves_same_frame_ad_three_alphas_and_source_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder, frame, expected = self.checkpoint(directory)
            output = Path(directory) / "gpu_input.npz"
            report = prepare_checkpoint(folder, output)
            arrays, provenance = _load_input(output, report["source_manifest"])
            np.testing.assert_array_equal(arrays["frame_bgr"], frame)
            for key, value in expected.items():
                np.testing.assert_array_equal(arrays[key], value)
            self.assertEqual(len(provenance["verified_source_files"]), 3)
            self.assertEqual(provenance["unavailable_source_files"], [])
            self.assertEqual(list(METHOD_KEYS), ["baseline_protection", "full_parent", "child_only"])
            self.assertEqual(provenance["source_manifest"]["phase"], "live")
            self.assertEqual(provenance["input_npz_sha256"], report["sha256"])
            with self.assertRaises(FileExistsError):
                prepare_checkpoint(folder, output)

    def test_source_change_and_decoded_frame_mismatch_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            folder, _, _ = self.checkpoint(directory)
            output = Path(directory) / "gpu_input.npz"
            prepare_checkpoint(folder, output)
            manifest = json.loads(output.with_suffix(".provenance.json").read_text())
            manifest["decoded_bgr_sha256"] = "0" * 64
            tampered = Path(directory) / "tampered.npz"
            with np.load(output, allow_pickle=False) as source:
                arrays = {key: source[key].copy() for key in source.files}
            arrays["source_manifest_json"] = np.asarray(json.dumps(manifest))
            np.savez_compressed(tampered, **arrays)
            with self.assertRaisesRegex(ValueError, "decoded BGR"):
                _load_input(tampered)
            (folder / "result.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Source checkpoint changed"):
                _load_input(output)

    def test_wrong_alpha_shape_range_and_missing_methods_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            _, frame, expected = self.checkpoint(directory)
            for kind in ("missing", "range", "shape"):
                arrays = {**expected, "frame_bgr": frame}
                key = METHOD_KEYS["full_parent"]
                if kind == "missing":
                    del arrays[key]
                elif kind == "range":
                    arrays[key] = np.full(frame.shape[:2], 255., np.float32)
                else:
                    arrays[key] = np.zeros((1, 1), np.float32)
                output = Path(directory) / f"bad_{kind}.npz"
                np.savez_compressed(output, **arrays)
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    _load_input(output)

    def test_timing_balance_is_checked_before_gpu_import_or_input_access(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "multiples of three"):
                check_input("nonexistent.npz", Path(directory) / "report.json", repeats=30, warmup=5)
            with self.assertRaisesRegex(ValueError, "multiples of three"):
                check_input("nonexistent.npz", Path(directory) / "report.json", repeats=1, warmup=6)


if __name__ == "__main__":
    unittest.main()
