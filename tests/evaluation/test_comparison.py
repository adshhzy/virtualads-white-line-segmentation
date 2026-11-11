"""Validate experiment contracts without running the expensive legacy algorithm."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from experiments.benchmarks.benchmark import _write_image
from experiments.evaluation.compare import VARIANTS, ensure_output_safety, mask_agreement, run_comparison
from experiments.evaluation.evaluate_video import evaluate_video, validate_roi


class ComparisonTests(unittest.TestCase):
    def test_agreement_reports_directional_changes_without_a_ground_truth_claim(self):
        reference = np.array([[255, 255], [0, 0]], dtype=np.uint8)
        candidate = np.array([[255, 0], [255, 0]], dtype=np.uint8)
        result = mask_agreement(reference, candidate)
        self.assertEqual(result["pixel_agreement"], .5)
        self.assertEqual(result["changed_pixels"], 2)
        self.assertEqual(result["added_band_pixels"], 1)
        self.assertEqual(result["removed_band_pixels"], 1)
        self.assertEqual(result["reference_band_pixels"], 2)
        with self.assertRaises(ValueError):
            mask_agreement(reference, np.zeros((4, 1), dtype=np.uint8))

    def test_output_cannot_replace_video_or_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for protected in (root / "comparison.mp4", root / "report.json"):
                protected.write_bytes(b"protected evidence")
                with self.assertRaisesRegex(ValueError, "overwrite an input/config"):
                    ensure_output_safety([root / "comparison.mp4"], root,
                                         ("comparison.mp4", "report.json"), root / "report.json")
                self.assertEqual(protected.read_bytes(), b"protected evidence")
            with self.assertRaisesRegex(ValueError, "escapes"):
                ensure_output_safety([], root, ["../outside.json"])

    def test_comparison_preserves_recursive_names_and_separates_profile_pass(self):
        events = []

        class Detector:
            def __init__(self, name, row):
                self.name, self.row = name, row

            def detect(self, image):
                events.append(("detect", self.name))
                mask = np.zeros(image.shape[:2], np.uint8)
                mask[self.row, :] = 255
                return mask

        detectors = {name: Detector(name, index + 1) for index, name in enumerate(VARIANTS)}

        def profile(detector, image):
            events.append(("profile", detector.name))
            return detector.detect(image), {"native_lsd": {"ms": .1, "calls": 1},
                                            "segment_filter": {"ms": .05, "calls": 1}}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / "input", root / "output"
            image = np.full((12, 16, 3), 80, dtype=np.uint8)
            _write_image(source / "nested" / "same.jpg", image)
            _write_image(source / "nested" / "same.png", image)
            with patch("experiments.evaluation.compare._variant_detectors", return_value=(detectors, {})), \
                    patch("white_line.profiling.profile_detector", side_effect=profile), redirect_stdout(StringIO()):
                report = run_comparison(source, output, repeats=2, warmup=1, profile_repeats=1)
            self.assertEqual(len(report["images"]), 2)
            first_profile = next(index for index, event in enumerate(events) if event[0] == "profile")
            self.assertEqual(first_profile, 9)  # Three uninstrumented calls for each of three variants.
            for name in VARIANTS:
                self.assertEqual(events.count(("detect", name)), 8)
                self.assertEqual(events.count(("profile", name)), 2)
                self.assertTrue((output / "masks" / name / "nested" / "same.jpg.png").is_file())
                self.assertTrue((output / "masks" / name / "nested" / "same.png.png").is_file())
            first = report["images"][0]
            self.assertEqual(first["agreement"]["baseline_vs_fixed_std"]["changed_pixels"], 32)
            self.assertEqual(first["variants"]["fixed_std"]["latency_ms"]["count"], 2)
            self.assertEqual(first["variants"]["baseline"]["profile_stages"]["native_lsd"]["exclusive_ms"]["count"], 1)
            self.assertEqual(len(first["source"]["sha256"]), 64)
            stored = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["images"][0]["source"]["sha256"], first["source"]["sha256"])
            self.assertTrue((output / "contact_sheet.jpg").is_file())

    def test_config_collision_is_rejected_before_any_image_decode(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            images, output = root / "input", root / "output"
            images.mkdir()
            output.mkdir()
            (images / "a.jpg").write_bytes(b"not decoded")
            config = output / "report.json"
            config.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overwrite an input/config"):
                run_comparison(images, output, config_path=config)
            self.assertEqual(config.read_text(encoding="utf-8"), "{}")


class VideoContractTests(unittest.TestCase):
    def test_roi_uses_xywh_and_rejects_out_of_frame_coordinates(self):
        self.assertEqual(validate_roi([10, 20, 30, 40], (80, 100, 3)), (10, 20, 40, 60))
        self.assertEqual(validate_roi(None, (80, 100, 3)), (0, 0, 100, 80))
        for roi in ([90, 0, 20, 20], [-1, 0, 20, 20], [0, 0, 0, 2], [0., 0, 10, 10]):
            with self.assertRaises(ValueError):
                validate_roi(roi, (80, 100, 3))

    def _run_fake_video(self, root, writer_opens=True, include_legacy=False, config=None):
        input_path, output_path = root / "input.mp4", root / "output"
        input_path.write_bytes(b"video placeholder used by mocked capture")
        frames = [np.full((64, 96, 3), index, np.uint8) for index in range(5)]
        captures, writers, calls, encoded = [], [], [], []

        class Capture:
            def __init__(self, path):
                # evaluate_video canonicalizes paths, including Windows 8.3
                # aliases; compare the same filesystem spelling in this mock.
                self.frames = frames if Path(path).resolve() == input_path.resolve() else encoded
                self.position, self.released = 0, False
                captures.append(self)

            def isOpened(self):
                return True

            def get(self, property_id):
                return {cv2.CAP_PROP_FPS: 25., cv2.CAP_PROP_FRAME_COUNT: float(len(self.frames)),
                        cv2.CAP_PROP_POS_MSEC: max(0, self.position - 1) * 40.}.get(property_id, 0.)

            def read(self):
                if self.position >= len(self.frames):
                    return False, None
                frame = self.frames[self.position].copy()
                self.position += 1
                return True, frame

            def release(self):
                self.released = True

        class Writer:
            def __init__(self, path, *args):
                self.released = False
                Path(path).write_bytes(b"mock encoded video")
                writers.append(self)

            def isOpened(self):
                return writer_opens

            def write(self, image):
                encoded.append(image.copy())

            def release(self):
                self.released = True

        class Detector:
            def __init__(self, **kwargs):
                pass

            def detect(self, image):
                mask = np.zeros(image.shape[:2], np.uint8)
                mask[image.shape[0] // 2:image.shape[0] // 2 + 3, 2:-2] = 255
                return mask

        class Tracker:
            def __init__(self, detector=None):
                pass

            def process(self, frame, frame_id, timestamp_ms, **kwargs):
                calls.append((frame_id, timestamp_ms, kwargs["roi_bbox"]))
                mask = np.zeros(frame.shape[:2], np.uint8)
                return SimpleNamespace(geometry=None, geometry_band=mask, visible_mask=mask,
                                       status="searching", confidence=0., measured=False,
                                       motion={"H": np.eye(3)}, timings_ms={"motion": .2},
                                       reason="test", reset_reason="")

        with patch("experiments.evaluation.evaluate_video.cv2.VideoCapture", Capture), \
                patch("experiments.evaluation.evaluate_video.cv2.VideoWriter", Writer), \
                patch("white_line.fixed.FixedDetector", Detector), \
                patch("white_line.baseline.BaselineDetector.detect", Detector.detect), \
                patch("white_line.tracker.TemporalLineTracker", Tracker), redirect_stdout(StringIO()):
            if writer_opens:
                report = evaluate_video(input_path, output_path, roi=[4, 5, 80, 50], start_frame=1, max_frames=3,
                                        include_legacy=include_legacy, config=config)
            else:
                with self.assertRaisesRegex(RuntimeError, "VideoWriter could not open codec"):
                    evaluate_video(input_path, output_path, max_frames=1)
                report = None
        return report, captures, writers, calls, encoded

    def test_video_processes_every_requested_frame_and_releases_resources(self):
        with tempfile.TemporaryDirectory() as folder:
            report, captures, writers, calls, encoded = self._run_fake_video(Path(folder))
            self.assertEqual(calls, [(1, 40., (4, 5, 84, 55)), (2, 80., (4, 5, 84, 55)), (3, 120., (4, 5, 84, 55))])
            self.assertEqual(len(encoded), 3)
            self.assertTrue(all(capture.released for capture in captures))
            self.assertTrue(all(writer.released for writer in writers))
            self.assertEqual(report["sequence"]["processed_frames"], 3)
            self.assertEqual(report["sequence"]["frame_stride"], 1)
            records = json.loads(Path(report["paths"]["frames_json"]).read_text(encoding="utf-8"))
            self.assertEqual([record["frame_id"] for record in records], [1, 2, 3])
            self.assertEqual(records[0]["tracker"]["motion"]["H"], np.eye(3).tolist())
            for record in records:
                timing = record["timings_ms"]
                self.assertAlmostEqual(timing["ema_total_ms"], timing["single_frame_ms"] + timing["ema_update_ms"])

    def test_failed_codec_releases_capture_and_writer(self):
        with tempfile.TemporaryDirectory() as folder:
            _, captures, writers, calls, encoded = self._run_fake_video(Path(folder), writer_opens=False)
            self.assertTrue(captures[0].released)
            self.assertTrue(writers[0].released)
            self.assertEqual(calls, [])
            self.assertEqual(encoded, [])

    def test_legacy_receives_supported_hough_setting_without_fixed_refinement(self):
        # Keep the real BaselineDetector constructor, but mock detect() to avoid LSD work.
        with tempfile.TemporaryDirectory() as folder:
            report, captures, writers, _, encoded = self._run_fake_video(
                Path(folder), include_legacy=True,
                config={"detector": {"lsd_refine": "STD", "use_hough_fallback": False}})
            self.assertEqual(report["legacy"]["parameters"], {"use_hough_fallback": False})
            self.assertFalse(report["detector"]["effective_parameters"]["use_hough_fallback"])
            self.assertIn("legacy_detect_ms", report["summary"]["latency_ms"])
            self.assertEqual(encoded[0].shape[1], 96 * 4)
            self.assertTrue(all(capture.released for capture in captures))
            self.assertTrue(all(writer.released for writer in writers))


if __name__ == "__main__":
    unittest.main()
