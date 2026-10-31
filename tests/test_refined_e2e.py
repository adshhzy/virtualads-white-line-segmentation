from multiprocessing import shared_memory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.integration.check_refined_e2e import layout_for, local_regions, shared_arrays, run_case


class RefinedE2EContractTests(unittest.TestCase):
    def test_every_worker_closes_even_when_first_close_fails(self):
        closed = []
        class FakeWorker:
            def __init__(self, interpreter, config):
                self.method = config["method"]
                self.metadata = {"source_sha256": {}}
            def request(self, command):
                return dict(kind="finished", profiles={}, source_sha256_at_end={})
            def close(self):
                closed.append(self.method)
                if self.method == "first":
                    raise RuntimeError("intentional close failure")
        with patch("scripts.integration.check_refined_e2e.Worker", FakeWorker):
            with self.assertRaisesRegex(RuntimeError, "intentional close failure"):
                run_case({"case": "fixture"}, ("first", "second"), "unused", ipc_only=True)
        self.assertEqual(closed, ["first", "second"])

    def test_bounded_shared_layout_and_local_roi_payload(self):
        layout, size = layout_for((32, 48))
        block = shared_memory.SharedMemory(create=True, size=size)
        arrays = {}
        try:
            arrays = shared_arrays(block, layout)
            self.assertEqual(arrays["roi_storage"].size, 3*32*48)
            arrays["roi_storage"][:30] = .75
            records = [dict(region_id="center_midline", bbox=[2,3,8,8], offset_elements=0, elements=30),
                       dict(region_id="left_penalty_front", bbox=None)]
            result = local_regions(arrays["roi_storage"], records, (32,48))
            self.assertEqual(result[0]["protection_alpha"].shape, (5,6))
            self.assertTrue(np.all(result[0]["protection_alpha"] == .75))
            self.assertTrue(np.shares_memory(result[0]["protection_alpha"], arrays["roi_storage"]))
            result.clear()
        finally:
            arrays.clear()
            block.close()
            block.unlink()

    def test_invalid_local_box_or_payload_is_rejected(self):
        storage = np.zeros(100, np.float32)
        with self.assertRaisesRegex(ValueError, "coordinates"):
            local_regions(storage, [dict(bbox=[-1,0,10,10], offset_elements=0, elements=110)], (20,20))
        with self.assertRaisesRegex(ValueError, "slice"):
            local_regions(storage, [dict(bbox=[0,0,10,10], offset_elements=1, elements=100)], (20,20))
        storage[0] = np.nan
        with self.assertRaisesRegex(ValueError, "normalized"):
            local_regions(storage, [dict(bbox=[0,0,10,10], offset_elements=0, elements=100)], (20,20))


if __name__ == "__main__":
    unittest.main()
