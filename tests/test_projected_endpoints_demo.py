"""Executable contracts for the external-projection integration example."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from scripts.integration.projected_endpoints_demo import (
    composite_external_ad,
    create_processor,
    process_external_frame,
    run_concurrent_batch,
    run_demo,
    synthetic_external_frame,
)


class ProjectedEndpointsDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_real_core_keeps_every_caller_frame_across_both_mode_switches(self):
        processor = create_processor(frame_shape=(360, 640, 3))
        previous_results = []
        try:
            for phase, mode in enumerate(("ordered", "independent", "ordered")):
                start = 4 * phase
                if phase:
                    kwargs = {"first_input_seq": start} if mode == "ordered" else {}
                    processor.set_processing_mode(mode, **kwargs)
                packets = [synthetic_external_frame(start + index, local_index=index,
                                                    shape=(360, 640)) for index in range(4)]
                snapshots = [packet.frame_bgr.copy() for packet in packets]
                results, calls = run_concurrent_batch(processor, packets)
                self.assertEqual(set(results), set(range(start, start + 4)))
                for packet, source in zip(packets, snapshots):
                    result = results[packet.input_seq]
                    self.assertEqual(result.frame_id, packet.frame_id)
                    self.assertEqual(result.timestamp_ms, packet.timestamp_ms)
                    self.assertEqual(result.scene_id, packet.scene_id)
                    self.assertEqual(result.diagnostics["processing_mode"], mode)
                    ordering = result.diagnostics["ordering"]
                    self.assertEqual(ordering["input_seq"], packet.input_seq)
                    self.assertEqual(ordering["execution_thread_id"],
                                     calls[packet.input_seq]["caller_thread_id"])
                    np.testing.assert_array_equal(packet.frame_bgr, source)
                    if mode == "independent":
                        self.assertEqual(ordering["ordering_wait_ms"], 0.)
                        self.assertFalse(result.diagnostics["history_used"])
                    previous_results.append((result, result.compose_protection_alpha().copy()))
                if phase == 2:
                    self.assertTrue(results[start].diagnostics["ordering"]["reset_requested"])
                    self.assertFalse(results[start].diagnostics["history_used"])
            self.assertEqual(processor.snapshot()["counters"]["processed"], 12)
        finally:
            processor.close()
        # Later calls, idle switching and closing cannot overwrite returned data.
        for result, saved_alpha in previous_results:
            np.testing.assert_array_equal(result.compose_protection_alpha(), saved_alpha)

    def test_roi_union_and_ad_composition_preserve_foreground_without_mutating_masks(self):
        packet = synthetic_external_frame(0, local_index=8, shape=(360, 640))
        processor = create_processor(frame_shape=packet.frame_bgr.shape)
        try:
            result = process_external_frame(processor, packet)
        finally:
            processor.close()
        self.assertEqual(sum(region.protection_alpha is not None for region in result.regions), 3)
        before = [(region.protection_alpha.copy(), region.raw_protection_alpha.copy())
                  for region in result.regions]
        frame_before = packet.frame_bgr.copy()
        foreground_before = packet.foreground_alpha.copy()
        ad_before = packet.ad_alpha.copy()
        composite, effective_ad, line_alpha = composite_external_ad(packet, result)
        expected_union = np.zeros(packet.frame_bgr.shape[:2], np.float32)
        for region in result.regions:
            x0, y0, x1, y1 = region.bbox
            self.assertEqual(region.protection_alpha.shape, (y1 - y0, x1 - x0))
            self.assertEqual(region.protection_alpha.dtype, np.float32)
            self.assertTrue(np.all((region.protection_alpha >= 0) & (region.protection_alpha <= 1)))
            np.maximum(expected_union[y0:y1, x0:x1], region.protection_alpha,
                       out=expected_union[y0:y1, x0:x1])
        np.testing.assert_array_equal(line_alpha, expected_union)
        total = np.maximum(expected_union, packet.foreground_alpha)
        np.testing.assert_array_equal(effective_ad, packet.ad_alpha * (1. - total))
        np.testing.assert_array_equal(composite[total == 1.], frame_before[total == 1.])
        unprotected = (total == 0.) & (packet.ad_alpha > 0)
        self.assertTrue(np.any(unprotected))
        self.assertTrue(np.any(composite[unprotected] != frame_before[unprotected]))
        player_outside_line = (packet.foreground_alpha == 1.) & (line_alpha == 0.)
        self.assertTrue(np.any(player_outside_line))
        np.testing.assert_array_equal(composite[player_outside_line], frame_before[player_outside_line])
        np.testing.assert_array_equal(packet.frame_bgr, frame_before)
        np.testing.assert_array_equal(packet.foreground_alpha, foreground_before)
        np.testing.assert_array_equal(packet.ad_alpha, ad_before)
        for region, (alpha, raw_alpha) in zip(result.regions, before):
            np.testing.assert_array_equal(region.protection_alpha, alpha)
            np.testing.assert_array_equal(region.raw_protection_alpha, raw_alpha)

    def test_compositor_rejects_cross_frame_or_coordinate_space_mismatches(self):
        packet = synthetic_external_frame(0, local_index=0, shape=(180, 320))
        processor = create_processor(frame_shape=packet.frame_bgr.shape)
        try:
            result = process_external_frame(processor, packet)
        finally:
            processor.close()
        mismatches = [replace(packet, frame_id=packet.frame_id + 1),
                      replace(packet, timestamp_ms=packet.timestamp_ms + 1.),
                      replace(packet, scene_id="other-camera"),
                      replace(packet, frame_bgr=np.zeros((180, 321, 3), np.uint8))]
        for other in mismatches:
            with self.subTest(frame_id=other.frame_id, scene=other.scene_id, shape=other.frame_bgr.shape):
                with self.assertRaisesRegex(ValueError, "does not belong"):
                    composite_external_ad(other, result)

    def test_invalid_earliest_caller_aborts_waiters_instead_of_skipping_its_frame(self):
        packets = [synthetic_external_frame(index, local_index=index, shape=(180, 320))
                   for index in range(4)]
        first = packets[0]
        invalid_priors = {"center_midline": {
            "endpoints": first.priors["center_midline"]["endpoints"], "widths": [0., 3.]}}
        packets[0] = replace(first, priors=invalid_priors)
        processor = create_processor(frame_shape=first.frame_bgr.shape)
        try:
            with self.assertRaisesRegex(RuntimeError, "Synchronous caller"):
                run_concurrent_batch(processor, packets)
            state = processor.snapshot()
            self.assertEqual(state["counters"]["processed"], 0)
            self.assertEqual(state["registered_sequences"], [])
            self.assertTrue(state["stopped"])
            self.assertIsNotNone(state["stop_reason"])
        finally:
            processor.close()

    def test_standalone_demo_writes_reviewable_report_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "示例"
            report = run_demo(output, frames_per_phase=4, width=320, height=180)
            persisted = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(json.loads(json.dumps(report)), persisted)
            self.assertTrue(all(persisted["assertions"].values()))
            self.assertEqual([phase["mode"] for phase in persisted["phases"]],
                             ["ordered", "independent", "ordered"])
            records = [frame for phase in persisted["phases"] for frame in phase["frames"]]
            self.assertEqual([record["input_seq"] for record in records], list(range(12)))
            self.assertEqual(len({record["frame_id"] for record in records}), 12)
            self.assertIn("report.json", (output / "index.html").read_text(encoding="utf-8"))
            for phase in persisted["phases"]:
                frame = phase["frames"][0]
                folder = output / frame["review"]
                projected = json.loads((folder / "projected.json").read_text(encoding="utf-8"))
                self.assertEqual(projected["frame_id"], frame["frame_id"])
                for name in ("original", "unprotected", "protected", "protection_alpha"):
                    path = folder / f"{name}.png"
                    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                    self.assertIsNotNone(image)
                    self.assertEqual(image.shape[:2], (180, 320))
            original_report = (output / "report.json").read_bytes()
            with self.assertRaises(FileExistsError):
                run_demo(output, frames_per_phase=4, width=320, height=180)
            self.assertEqual((output / "report.json").read_bytes(), original_report)


if __name__ == "__main__":
    unittest.main()
