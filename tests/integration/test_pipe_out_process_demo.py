"""Regression checks for the production-shaped PipeOut adapter seams."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from examples.pipe_out_process_demo import Config, PipeOutProcess, WHITE_LINE_PARENT_POINTS, WHITE_LINE_TARGET_POINTS


class PipeOutExampleTests(unittest.TestCase):
    def test_missing_host_config_keys_select_batched_gpu_and_warm_once(self):
        shape = (1080, 1920, 3)
        worker = PipeOutProcess(SimpleNamespace(render_device="cuda:0"), None, None, shape)
        with patch.object(worker, "_device_context", return_value=nullcontext()), \
                patch("examples.pipe_out_process_demo.FullLineSegmenter") as segmenter:
            worker._init_white_line_protection()
        options = segmenter.call_args.kwargs
        self.assertEqual(options["processing_mode"], "independent")
        self.assertEqual(options["independent_correction_mode"], "evidence")
        self.assertTrue(options["retry_rejected_targets"] and options["retry_blurred_targets"])
        self.assertEqual(options["observer_options"], {"lsd_backend": "torch_parallel", "merge_target_reviews": True})
        segmenter.return_value.start_observers.assert_called_once_with(frame_shape=shape)

    def test_shared_keypoints_and_per_frame_override(self):
        table = np.zeros((57, 3))
        parents = np.array([[[x, -0.3, 0], [x, 0.3, 0]] for x in (0, -9, 9)])
        targets = parents * [1, .4, 1]
        table[np.asarray(WHITE_LINE_PARENT_POINTS)] = parents
        table[np.asarray(WHITE_LINE_TARGET_POINTS)] = targets
        worker = PipeOutProcess(Config(), None, table, (360, 640, 3))
        actual = worker._white_line_geometry({})
        np.testing.assert_array_equal(actual[0], parents)
        np.testing.assert_array_equal(actual[1], targets)
        moved = {"parent_segments_world": parents + [2, 0, 0],
                 "segments_world": targets + [2, 0, 0]}
        actual = worker._white_line_geometry(moved)
        np.testing.assert_array_equal(actual[0], moved["parent_segments_world"])
        np.testing.assert_array_equal(actual[1], moved["segments_world"])

    def test_distorted_closeup_restores_full_width_and_each_route_uses_one_fit(self):
        shape = (360, 640, 3)
        worker = PipeOutProcess(Config(white_line_backend="opencv"), None, None, shape)
        worker._init_white_line_protection()
        self.addCleanup(worker.white_line_processor.close)
        frame = np.full(shape, (36, 100, 46), dtype=np.uint8)
        parents = np.array([[[x, -.3, 0.], [x, .3, 0.]] for x in (0., -4., 4.)])
        pose = np.diag([1., -1., -1., 1.])
        pose[2, 3] = 1.
        data = dict(frame_id=2, frame_status="main", K=np.array([[800., 0., 320.], [0., 800., 180.], [0., 0., 1.]]),
                    w2c=pose, dist_coeffs=[1e-8, 0., 0., 0.], parent_segments_world=parents,
                    segments_world=parents * [1., .4, 1.])
        detector = worker.white_line_processor
        with patch.object(detector, "process_projected", wraps=detector.process_projected) as locate, \
                patch.object(worker, "send_data") as send:
            worker._output_frame(frame, data)
        locate.assert_called_once()
        self.assertIs(locate.call_args.args[0], frame)
        widths = locate.call_args.kwargs["priors"]["center_midline"]["widths"]
        np.testing.assert_array_equal(widths, [64., 64.])
        self.assertEqual(send.call_count, 2)
        first = send.call_args_list[0].args[3]
        self.assertIs(first, send.call_args_list[1].args[3])
        self.assertEqual(len(first), 1)
        item = first[0]
        self.assertAlmostEqual(item["mask"][180 - item["bbox"][1]].sum(), 96., delta=1.)
