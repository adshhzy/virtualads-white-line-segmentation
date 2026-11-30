"""Runnable VirtualAds output-process integration. See docs/PROJECTED_ENDPOINTS_INTEGRATION.md."""
import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import logging
import multiprocessing as mp
from pathlib import Path
import sys

import cv2
import numpy as np

# Bootstrap only the standalone script. Spawned workers inherit the caller's path.
if __name__ == "__main__" and not __package__:
    core_dir = Path(__file__).resolve().parents[1] / "core"
    if (core_dir / "white_line").is_dir():
        sys.path.insert(0, str(core_dir))
from white_line import FullLineSegmenter, LineGeometry, attach_protection, compose_protection_alpha
from white_line.protection_core import protection_alpha

WHITE_LINE_ROWS = (12, 1, 4)
WHITE_LINE_PARENT_POINTS = ((1, 28), (4, 24), (5, 25))
WHITE_LINE_TARGET_POINTS = ((31, 34), (30, 33), (32, 35))
SKIPPED = {"no_handle", "not_main_lens", "clean_frame_is_null", "process_time_out"}
SPAWN = mp.get_context("spawn")
logger = logging.getLogger(__name__)


@dataclass
class Config:
    white_line_backend: str = "torch_parallel"
    white_line_merge_target_reviews: bool = True
    white_line_retry_rejected_targets: bool = True
    white_line_retry_blurred_targets: bool = True
    white_line_width_m: float = 0.12
    render_device: str = "cuda:0"
    way_count: int = 2


class PipeOutProcess(SPAWN.Process):
    """One detector per output process. Only the example transport uses a Connection."""

    def __init__(self, config, connection, shared_line_world_coords_3D, frame_shape):
        super().__init__()
        self.config = config
        self.connection = connection
        self.shared_line_world_coords_3D = shared_line_world_coords_3D
        self.frame_shape = frame_shape
        self.render_device = config.render_device
        self.white_line_processor = None

    def _device_context(self):
        if self.white_line_backend == "opencv":
            return nullcontext()
        import torch
        return torch.cuda.device(self.render_device)

    def _init_white_line_protection(self):
        self.white_line_backend = getattr(self.config, "white_line_backend", "torch_parallel")
        gpu = self.white_line_backend == "torch_parallel"
        retry = gpu and getattr(self.config, "white_line_retry_rejected_targets", True)
        options = {"lsd_backend": self.white_line_backend}
        if retry:
            options["merge_target_reviews"] = getattr(self.config, "white_line_merge_target_reviews", True)
        with self._device_context():
            self.white_line_processor = FullLineSegmenter(
                processing_mode="independent", independent_correction_mode="evidence",
                retry_rejected_targets=retry,
                retry_blurred_targets=retry and getattr(self.config, "white_line_retry_blurred_targets", True),
                diagnostics_level="minimal", observer_options=options,
            )
            self.white_line_processor.freeze_widths(fallback_widths=getattr(self.config, "white_line_width_m", 0.12))
            if gpu:
                self.white_line_processor.start_observers(frame_shape=self.frame_shape)

    def _white_line_geometry(self, data_dict):
        """每次检测按同一份共享快照提取本场几何；显式的本帧几何优先。"""
        parents = data_dict.get("parent_segments_world")
        targets = data_dict.get("segments_world")
        if parents is not None:
            return parents, targets if targets is not None else self._white_line_targets(parents)

        if self.shared_line_world_coords_3D is None:
            parents = getattr(self.config, "parent_segments_world", None)
            if parents is None:
                raise ValueError("缺少本场共享线表或显式父线坐标")
            if targets is None:
                targets = getattr(self.config, "segments_world", None)
        else:
            shared = self.shared_line_world_coords_3D
            with shared.get_lock() if hasattr(shared, "get_lock") else nullcontext():
                table = np.array(shared[:], dtype=np.float64, copy=True)
            indexed_targets = None
            if table.ndim == 3 and table.shape[0] >= 23 and table.shape[1:] in ((2, 2), (2, 3)):
                parents = table[list(WHITE_LINE_ROWS)]
            elif table.shape in ((57, 2), (57, 3)):
                parents = table[np.asarray(WHITE_LINE_PARENT_POINTS)]
                indexed_targets = table[np.asarray(WHITE_LINE_TARGET_POINTS)]
            else:
                raise ValueError(f"无法识别共享场地表形状 {table.shape}，需要原始顺序的线段表或 57 点表")
            if getattr(self.config, "white_line_center_world", False):
                origin = parents[0, :, :2].mean(axis=0)
                parents[:, :, :2] -= origin
                if indexed_targets is not None:
                    indexed_targets[:, :, :2] -= origin
            if targets is None:
                targets = indexed_targets
        if targets is None:
            # 23 条线表没有六个弧线交点；仅调整场宽时，物理半径及弦长保持不变。
            targets = self._white_line_targets(parents)
        return parents, targets

    @staticmethod
    def _white_line_targets(parents):
        """保留既有业务子段长度（米），沿本场拟合父线的实际方向截取。"""
        parents = np.asarray(parents, dtype=np.float64)
        if parents.shape not in ((3, 2, 2), (3, 2, 3)):
            raise ValueError("三条父线应为 (3,2,2) 或 (3,2,3)")
        delta = parents[:, 1] - parents[:, 0]
        lengths = np.linalg.norm(delta, axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths == 0):
            raise ValueError("父线端点必须有限且不重合")
        offsets = np.array([[-9.15, 9.15], [-7.32, 7.31], [-7.32, 7.31]])
        unit = delta / lengths[:, None]
        return parents.mean(axis=1)[:, None, :] + offsets[:, :, None] * unit[:, None, :]

    def _distorted_straight_lines(self, frame, frame_id, K, w2c, coeffs, parents, targets):
        """以保护子段的两个畸变投影端点确定一条直线，在同一直线上观察父段。"""
        ids = ("center_midline", "left_penalty_front", "right_penalty_front")
        widths = self.white_line_processor.width_profile["widths_world"]
        # 每个端点仅投影中心和两侧漆边，三组父子段共用一次正向投影。
        xy_groups = []
        for group in (parents, targets):
            points = np.asarray(group, dtype=np.float64)
            if points.shape not in ((3, 2, 2), (3, 2, 3)) or not np.isfinite(points).all():
                raise ValueError("需要三条有限的地面线段")
            if points.shape[-1] == 3 and np.any(np.abs(points[..., 2]) > 1e-8):
                raise ValueError("白线世界坐标必须位于地面")
            xy_groups.append(points[..., :2])
        xy = np.stack(xy_groups)
        delta = xy[:, :, 1] - xy[:, :, 0]
        length = np.linalg.norm(delta, axis=-1)
        if np.any(length <= 1e-8):
            raise ValueError("世界线段端点不能重合")
        normal = np.stack((-delta[..., 1], delta[..., 0]), axis=-1) / length[..., None]
        half_widths = .5 * np.array([widths[key] for key in ids])
        offset = normal * half_widths[None, :, None]
        samples = np.stack((xy, xy - offset[:, :, None], xy + offset[:, :, None]), axis=-2)
        pose = np.asarray(w2c, dtype=np.float64)
        camera = samples @ pose[:3, :2].T + pose[:3, 3]
        in_front = (camera[..., 2] > 1e-6).all(axis=(-1, -2))
        camera[~in_front] = (0., 0., 1.)
        coeffs = np.asarray(coeffs, dtype=np.float64).ravel()
        if len(coeffs) < 4:
            coeffs = np.pad(coeffs, (0, 4 - len(coeffs)))
        zero = np.zeros(3)
        uv, _ = cv2.projectPoints(camera.reshape(-1, 3), zero, zero, np.asarray(K, np.float64), coeffs)
        uv = uv.reshape(2, 3, 2, 3, 2)
        valid = in_front & np.isfinite(uv).all(axis=(-1, -2, -3))
        parents_px, targets_px, wide_targets = {}, {}, {}
        for i, key in enumerate(ids):
            if not valid[1, i]:
                continue
            child = uv[1, i, :, 0]
            axis = child[1] - child[0]
            span = np.linalg.norm(axis)
            if span < 1e-6:
                continue
            axis /= span
            normal_px = np.array([-axis[1], axis[0]])
            pixel_widths = np.abs((uv[:, i, :, 2] - uv[:, i, :, 1]) @ normal_px)
            if np.min(pixel_widths[1]) <= 1e-8:
                continue
            # 像素观察器的输入宽度上限为 64 px。极近景的保护仍使用实际投影宽度。
            target = dict(endpoints=child, widths=np.minimum(pixel_widths[1], 64.))
            targets_px[key] = parents_px[key] = target
            if np.max(pixel_widths[1]) > 64.:
                wide_targets[key] = pixel_widths[1]
            if valid[0, i] and np.min(pixel_widths[0]) > 1e-8:
                along = (uv[0, i, :, 0] - child[0]) @ axis
                order = np.argsort(along)
                bounds = np.array([min(along[order[0]], 0.), max(along[order[1]], span)])
                parents_px[key] = dict(endpoints=child[0] + bounds[:, None] * axis,
                                       widths=np.minimum(pixel_widths[0, order], 64.))
        result = self.white_line_processor.process_projected(
            frame, int(frame_id), 0., priors=targets_px, parent_priors=parents_px)
        items = []
        for region in result.regions:
            if region.region_id in wide_targets:
                endpoints = targets_px[region.region_id]["endpoints"]
                if region.status == "protected":
                    endpoints = (region.protection_geometry.p0, region.protection_geometry.p1)
                line = LineGeometry(*endpoints, *wide_targets[region.region_id])
                edges = np.stack((line.p0, line.p1))
                offset = .5 * wide_targets[region.region_id][:, None] * line.normal
                corners = np.concatenate((edges - offset, edges + offset))
                size = (frame.shape[1], frame.shape[0])
                x0, y0 = np.clip(np.floor(corners.min(0)), 0, size).astype(int)
                x1, y1 = np.clip(np.ceil(corners.max(0)) + 1, 0, size).astype(int)
                if x1 > x0 and y1 > y0:
                    alpha = protection_alpha((y1-y0, x1-x0), line.translated(-x0, -y0),
                                             policy="strict", margin_px=0., feather_px=0.,
                                             end_margin_px=0., inside_feather_px=0.)
                    if alpha.any():
                        items.append(dict(bbox=(x0, y0, x1, y1), protection_alpha=alpha))
            elif region.status == "protected":
                items.append(region)
        return items

    def _apply_white_line_protection(self, frame, data_dict, frame_id):
        detector = self.white_line_processor
        K, w2c = data_dict.get("K"), data_dict.get("w2c")
        if detector is None or K is None or w2c is None:
            return data_dict
        try:
            parents, targets = self._white_line_geometry(data_dict)
            coeffs = data_dict.get("dist_coeffs")
            with self._device_context():
                if coeffs is not None and np.any(coeffs):
                    regions = self._distorted_straight_lines(frame, frame_id, K, w2c, coeffs, parents, targets)
                else:
                    result = detector.process(
                        frame, int(frame_id), timestamp_ms=0.0, K=K, w2c=w2c,
                        parent_segments_world=parents, segments_world=targets,
                    )
                    regions = [r for r in result.regions if r.status == "protected"]
            return attach_protection(data_dict, regions) if regions else data_dict
        except Exception:
            logger.exception(f"[pipe_out] 白线保护失败 frame_id={frame_id}")
            return data_dict

    def _output_frame(self, frame, data):
        frame_id = data["frame_id"]
        if data["frame_status"] in SKIPPED:
            for way in range(1, self.config.way_count + 1):
                self.send_data(way, frame_id, [], [])
            return
        # The caller supplies the original frame paired with THIS frame_id.
        protected = self._apply_white_line_protection(frame, data, frame_id)
        masks = [*protected.get("mask_coor_list", ()), *protected.get("channel_logo_mask", ())]
        for way in range(1, self.config.way_count + 1):
            params = protected.get(f"ad_params_{way}", protected.get("ad_params", []))
            self.send_data(way, frame_id, params, masks)

    def send_data(self, way, frame_id, ad_params, masks):
        # In VirtualAds call send_data(self.pipe_outputs[way], frame_id, ad_params, masks).
        self.connection.send((way, frame_id, ad_params, masks))

    def run(self):
        try:
            self._init_white_line_protection()
            while True:
                try:
                    packet = self.connection.recv()
                except EOFError:
                    break
                if packet is None:
                    break
                self._output_frame(*packet)
        finally:
            if self.white_line_processor is not None:
                self.white_line_processor.close()
            self.connection.close()


def demo_packets(parents, shape):
    """Synthetic camera looking down at the pitch. Paint is drawn in distorted image space."""
    height, width = shape[:2]
    K = np.array([[1200., 0., width/2], [0., 1200., height/2], [0., 0., 1.]])
    for frame_id, (camera_x, k1, status) in enumerate((
            (52.5, 0., "main"), (35., 0., "main"), (35., -.07, "main"),
            (35., -.07, "not_main_lens"))):
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = [-camera_x, 34., 40.]
        coeffs = np.array([k1, 0., 0., 0., 0.])
        image = np.full(shape, (34, 108, 48), np.uint8)
        for p0, p1 in parents:
            world = np.linspace(p0, p1, 80)
            pixels, _ = cv2.projectPoints(world, np.array([np.pi, 0., 0.]), pose[:3, 3], K, coeffs)
            cv2.polylines(image, [pixels.round().astype(np.int32)], False, (235, 235, 235), 3)
        foreground = {"bbox": (5, 5, 13, 13), "mask": np.ones((8, 8), np.float32)}
        logo = {"bbox": (20, 20, 24, 24), "mask": np.ones((4, 4), np.float32)}
        data = dict(frame_id=frame_id, frame_status=status, K=K, w2c=pose, dist_coeffs=coeffs,
                    mask_coor_list=[foreground], channel_logo_mask=[logo],
                    ad_params_1=["example-ad-A"], ad_params_2=["example-ad-B"])
        yield image, data


class DemoFieldTable:
    """Expose the host's shaped slice interface on a portable shared array."""
    def __init__(self, table):
        self.shape = table.shape
        self.values = SPAWN.Array("d", table.ravel())

    def __getitem__(self, key):
        with self.values.get_lock():
            table = np.frombuffer(self.values.get_obj(), dtype=np.float64).reshape(self.shape)
            return table[key].copy()


def run_demo(config, output):
    shape = (1080, 1920, 3)
    table = np.zeros((23, 2, 3))
    table[list(WHITE_LINE_ROWS)] = [
        [[52.5, 0., 0.], [52.5, 68., 0.]],
        [[16.5, 13.84, 0.], [16.5, 54.16, 0.]],
        [[88.5, 13.84, 0.], [88.5, 54.16, 0.]],
    ]
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    shared = DemoFieldTable(table)
    parent, child = SPAWN.Pipe()
    process = PipeOutProcess(config, child, shared, shape)
    process.start()
    child.close()
    try:
        for frame, data in demo_packets(table[list(WHITE_LINE_ROWS)], shape):
            parent.send((frame, data))
            frame_id = data["frame_id"]
            expected_lines = (1, 2, 2, 0)[frame_id]
            for way in range(1, config.way_count + 1):
                route, returned_id, params, masks = parent.recv()
                assert (route, returned_id) == (way, frame_id)
                if data["frame_status"] in SKIPPED:
                    assert not masks and not params
                    continue
                assert params == data[f"ad_params_{way}"]
                assert len(masks) == expected_lines + 2  # foreground, lines, logo
                assert masks[0]["bbox"] == (5, 5, 13, 13) and masks[-1]["bbox"] == (20, 20, 24, 24)
                for item in masks[1:-1]:
                    x0, y0, x1, y1 = item["bbox"]
                    mask = item["mask"]
                    assert mask.shape == (y1-y0, x1-x0) and mask.dtype == np.float32
                    assert np.any(mask) and frame[y0:y1, x0:x1, 0][mask > 0].mean() > 150
                if way == 1 and output is not None:
                    alpha = compose_protection_alpha(shape, masks)[..., None]
                    preview = (frame * alpha + (1-alpha) * np.array([180, 80, 180])).astype(np.uint8)
                    if not cv2.imwrite(str(output / f"{frame_id}-protected.png"), preview):
                        raise OSError("Could not write preview")
            path = "skip" if data["frame_status"] in SKIPPED else (
                "process_projected" if np.any(data["dist_coeffs"]) else "process")
            print(f"frame={frame_id} path={path} protected_lines={expected_lines} routes={config.way_count}")
        parent.send(None)
    finally:
        parent.close()
        process.join()
    if process.exitcode:
        raise RuntimeError(f"PipeOutProcess exited with code {process.exitcode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("torch_parallel", "opencv"), default="torch_parallel")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="New directory for composite previews")
    args = parser.parse_args()
    run_demo(Config(white_line_backend=args.backend, render_device=args.device), args.output)
