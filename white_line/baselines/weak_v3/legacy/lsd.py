import math
import os
from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import KDTree


def cluster_line_segments(segments, dist_thresh=2.0):
    """
    分段线段端点拼接（原 SoccerLSD.cluster_line_segments，抽离成独立函数）。

    把端点接近（< dist_thresh）的线段按方向依次拼接成更长的线段。
    segments: [N,4] 数组，每行 (x1, y1, x2, y2)
    返回: list，每个元素是该聚类线段的 [K,4] 数组
    """
    segment_info = []
    all_endpoints = []
    endpoint2seg = defaultdict(list)

    for idx, seg in enumerate(segments):
        start, end = seg[0:2], seg[2:4]
        segment_info.append({
            'id': idx,
            'start': start,
            'end': end,
            'used': False,
        })
        all_endpoints.append(start)
        all_endpoints.append(end)
        endpoint2seg[tuple(start)].append(idx)
        endpoint2seg[tuple(end)].append(idx)

    kd_tree = KDTree(all_endpoints)
    line_lst = []

    for seg_info in segment_info:
        if seg_info['used']:
            continue
        current_line = [
            np.concatenate([seg_info['start'].copy(), seg_info['end'].copy()], axis=0)
        ]
        seg_info['used'] = True
        current_end = seg_info['end'].copy()

        while True:
            found = False
            distances, indices = kd_tree.query(current_end, k=10,
                                               distance_upper_bound=dist_thresh)
            for dist, idx in zip(distances, indices):
                if np.isinf(dist) or idx >= len(all_endpoints):
                    continue
                neighbor_pt = all_endpoints[idx]
                for seg_id in endpoint2seg.get(tuple(neighbor_pt), []):
                    seg = segment_info[seg_id]
                    if seg['used']:
                        continue
                    if np.linalg.norm(seg['start'] - neighbor_pt) < 1e-6:
                        if np.linalg.norm(current_end - seg['start']) <= dist_thresh:
                            current_line.append(
                                np.concatenate([seg['start'].copy(), seg['end'].copy()], axis=0)
                            )
                            seg['used'] = True
                            current_end = seg['end'].copy()
                            found = True
                            break
                    elif np.linalg.norm(seg['end'] - neighbor_pt) < 1e-6:
                        if np.linalg.norm(current_end - seg['end']) <= dist_thresh:
                            current_line.append(
                                np.concatenate([seg['start'].copy(), seg['end'].copy()], axis=0)
                            )
                            seg['used'] = True
                            current_end = seg['start'].copy()
                            found = True
                            break
                if found:
                    break
            if not found:
                break

        line_lst.append(np.stack(current_line, axis=0))

    return line_lst


class WhiteLineDetector:
    """
    抽取 SoccerLSD 分段检测的核心逻辑，去掉相机内外参(K/w2c)依赖，
    直接对输入 BGR 图像做球场白线检测，输出白线粗线的二值 mask (0/255)。

    与 SoccerLSD 的对应关系：
      - 分段检测   : SoccerLSD.__call__ 按 line_names 逐段调用 _lsd_ocv_backend
                      -> 本类把图像沿竖直方向切成 step 个条带 ROI，逐条带做 LSD 检测
      - 球场分割   : SoccerLSD._soccer_field_segmentation(inside=True)
      - 线段过滤   : SoccerLSD._lsd_ocv_backend 内 球场mask/越界 过滤（额外加白色中点过滤，
                     因为无相机参数时无法用窄 ROI 约束线段位置，草纹噪声段需剔除）
      - 融合拟合   : SoccerLSD.fusion_and_fit + line_fitting
                      -> 本类用「长度加权角度直方图找候选方向 + 法向投影峰值找共线一致集」
                         还原主直线，弧线/噪声段因投影分散或方向不一致被剔除

    与 SoccerLSD 的差异（鲁棒性增强）：
      - 升采样 : 低分辨率小图直接跑 LSD 检不出细线，先放大到最短边 >= min_short_edge
      - 任意角度 : 不限定竖直，支持倾斜直线（如 5D0AE877 的 ~70° 斜线）
      - Hough 兜底 : LSD 白色段过少时，用 HoughLinesP 检测线段补充
    """

    def __init__(
        self,
        step=1,                               # 分段数（整图一次 LSD，v6 为提速默认 1）
        field_hsv_range_inside=[[15, 20, 30], [85, 220, 255]],
        white_v_min=None,                     # 段中点白色先验：HSV 亮度下限；None 时自适应取全图 V 的 P85
        white_s_max=120,                      # 段中点白色先验：HSV 饱和度上限
        ransac_residual_threshold=4,          # 同 SoccerLSD.ransac_residual_threshold
        n_pts_per_pix=200 / 1280,             # 同 SoccerLSD.n_pts_per_pix
        min_seg_length=6,                     # 保留的最短线段的像素长度（抗噪，原图直测取小）
        frame_border=2,                       # 同 SoccerLSD.frame_border
        mask_half_width=None,                 # 粗线 mask 半宽；None 时按检测白线宽度自动估计
        use_upscale=True,                     # 是否对极小图升采样后再检测
        min_short_edge=120,                   # 升采样目标：最短边 >= 该值（原图直测为主）
        use_hough_fallback=True,              # 白色段过少时是否用 Hough 兜底
        hough_min_lines=3,                    # 白色段少于该条时触发 Hough 兜底
        top_k_dirs=4,                         # 长度加权角度直方图取前几个候选方向
        ang_tol=10.0,                         # 候选方向容差（度）：段角度与该方向的偏差上限
        min_inlier_len=20,                    # 直线一致集的最小长度和（像素），低于视为未检测到
        ransac_iters=40,                      # 向量化 RANSAC 迭代次数
        band_n_samples=12,                    # 白带校正沿主方向采样点数
        band_step=3,                          # 白带校正法向扫描步长（像素）
    ):
        self.step = step
        self.field_lower_hsv_inside = np.array(field_hsv_range_inside[0])
        self.field_upper_hsv_inside = np.array(field_hsv_range_inside[1])
        self.white_v_min = white_v_min
        self.white_s_max = white_s_max
        self.ransac_residual_threshold = ransac_residual_threshold
        self.n_pts_per_pix = n_pts_per_pix
        self.min_seg_length = min_seg_length
        self.frame_border = frame_border
        self.mask_half_width = mask_half_width if mask_half_width is not None else 2.0
        self.use_upscale = use_upscale
        self.min_short_edge = min_short_edge
        self.use_hough_fallback = use_hough_fallback
        self.hough_min_lines = hough_min_lines
        self.top_k_dirs = top_k_dirs
        self.ang_tol = ang_tol
        self.min_inlier_len = min_inlier_len
        self.ransac_iters = ransac_iters
        self.band_n_samples = band_n_samples
        self.band_step = band_step

        self.line_segment_detector = cv2.createLineSegmentDetector(
            refine=cv2.LSD_REFINE_ADV,  # 同 SoccerLSD
            sigma_scale=0.4,
            scale=0.7,                  # v6 提速：LSD 检测图缩放 0.7（0.8 稳定但略慢）
            ang_th=30,
        )

    # ---------- 预处理：升采样 ----------
    @staticmethod
    def _upscale(image_bgr, min_short_edge):
        h, w = image_bgr.shape[:2]
        short_edge = min(h, w)
        if short_edge >= min_short_edge:
            return image_bgr, 1.0
        scale = min_short_edge / float(short_edge)
        up = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return up, scale

    # ---------- 球场分割（参考 SoccerLSD._soccer_field_segmentation, inside=True） ----------
    def _soccer_field_segmentation(self, image_bgr):
        kernel_size = (9, 9)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb = cv2.GaussianBlur(image_rgb, kernel_size, 0)
        image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(image_hsv, self.field_lower_hsv_inside, self.field_upper_hsv_inside)

        kernel = np.ones((10, 10), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    # ---------- 线段过滤（场内 + 越界 + 长度 + 白色中点先验） ----------
    def _filter_segments(self, lines, field_mask, hsv, v_min=None):
        """
        过滤线段，返回 [N,4] 数组（该 ROI 坐标系）。
        lines: (N,4) 候选线段
        field_mask: 该 ROI 的球场 mask
        hsv: 该 ROI 的 HSV 图（用于白色先验）
        v_min: 白色先验亮度阈值；None 时自适应取该 ROI 的 V 分位数
        """
        h, w = field_mask.shape[:2]
        x_border = w - self.frame_border
        y_border = h - self.frame_border
        S = hsv[:, :, 1].astype(np.float32)
        V = hsv[:, :, 2].astype(np.float32)

        if v_min is None:
            v_min = float(np.percentile(V, 85))

        segs = []
        for l2 in lines:
            x1, y1, x2, y2 = l2
            # - 长度过滤（抗噪）
            if math.hypot(x2 - x1, y2 - y1) < self.min_seg_length:
                continue
            # - 越界过滤
            if x1 < 0 or y1 < 0 or x2 > x_border or y2 > y_border:
                continue
            # - 球场内过滤：端点至少一个落在场内（同 SoccerLSD 的 or 逻辑）
            in1 = (0 <= int(y1) < h and 0 <= int(x1) < w and field_mask[int(y1), int(x1)] != 0)
            in2 = (0 <= int(y2) < h and 0 <= int(x2) < w and field_mask[int(y2), int(x2)] != 0)
            if not (in1 or in2):
                continue
            # - 白色先验：段中点需落在白亮区域（HSV V 高 S 低），剔除草纹噪声段
            mx, my = int((x1 + x2) / 2), int((y1 + y2) / 2)
            if 0 <= my < h and 0 <= mx < w:
                if not (V[my, mx] > v_min and S[my, mx] < self.white_s_max):
                    continue
            segs.append(l2)
        return np.asarray(segs, dtype=np.float32) if len(segs) else np.zeros((0, 4), dtype=np.float32)

    # ---------- 整图灰度预处理（CLAHE 一次，供所有条带复用） ----------
    @staticmethod
    def _preprocess_gray(image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    # ---------- 逐条带 LSD 检测（复用整图 CLAHE 灰度） ----------
    def _lsd_detect_in_roi(self, roi_gray, field_mask, roi_hsv, v_min=None):
        lines, _, _, _ = self.line_segment_detector.detect(roi_gray)
        if lines is None:
            return np.zeros((0, 4), dtype=np.float32)
        lines = lines[:, 0, :]  # (N,1,4) -> (N,4)
        return self._filter_segments(lines, field_mask, roi_hsv, v_min)

    # ---------- Hough 兜底（LSD 白色段过少时，复用整图灰度） ----------
    def _hough_detect_in_roi(self, roi_gray, field_mask, roi_hsv, v_min=None):
        edges = cv2.Canny(roi_gray, 40, 90, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, rho=1, theta=np.pi / 180,
            threshold=25, minLineLength=self.min_seg_length, maxLineGap=8,
        )
        if lines is None:
            return np.zeros((0, 4), dtype=np.float32)
        lines = lines[:, 0, :].astype(np.float32)
        return self._filter_segments(lines, field_mask, roi_hsv, v_min)

    # ---------- 候选方向（长度加权角度直方图主峰） ----------
    @staticmethod
    def _seg_angle_deg(p1, p2):
        return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180

    @staticmethod
    def _ang_diff(a, b):
        d = abs(a - b) % 180
        return min(d, 180 - d)

    def _candidate_directions(self, segments, ang_bin=5.0):
        """长度加权角度直方图，返回前 top_k_dirs 个主峰中心角度（去相邻 bin）"""
        n = len(segments)
        angs = np.array([self._seg_angle_deg(s[:2], s[2:]) for s in segments])
        lens = np.array([math.hypot(s[2] - s[0], s[3] - s[1]) for s in segments])

        nbins = int(round(180 / ang_bin))
        hist, edges = np.histogram(angs, bins=nbins, range=(0, 180), weights=lens)
        order = np.argsort(hist)[::-1]
        peaks = []
        for b in order:
            if hist[b] <= 0:
                break
            if any(abs(b - p) <= 1 for p in peaks):
                continue
            peaks.append(b)
            if len(peaks) >= self.top_k_dirs:
                break
        return [(edges[b] + edges[b + 1]) / 2.0 for b in peaks]

    # ---------- 共线一致集：方向簇内线段级 RANSAC + PCA 中线提取 ----------
    def _line_from_direction(self, segments, dir_ang, up_hsv=None, field_mask=None, v_min=None):
        """
        在 dir_ang 方向附近找共线一致集（线段级 RANSAC），再做 PCA 中线提取：
        1) 只保留方向与 dir_ang 夹角 < ang_tol 的段（方向簇）
        2) RANSAC：随机采样两条段定线（过两段中点），统计两端点到线距离 < bin_w 的段，
           取长度和最大的一致集（此时一致集可能只覆盖白线一侧边缘）
        3) 扩展收集：方向簇内所有端点到粗拟合线距离 < extend_w 的段
           （纳入白线另一侧边缘，避免中线贴边）
        4) 加权 PCA（按段长加权）提取中线：质心 + 第一主成分
        5) 像素级白带校正：沿拟合线法向扫描白色像素带，取白带中心校正中线位置、
           白带宽度作为真实粗线宽度（有 up_hsv 时）
        6) 返回 {segments, p_min, p_max, mean, direction, score, half_width}
        """
        keep = []
        for s in segments:
            if self._ang_diff(self._seg_angle_deg(s[:2], s[2:]), dir_ang) <= self.ang_tol:
                keep.append(s)
        if len(keep) < 2:
            return None
        keep = np.asarray(keep, dtype=np.float32)
        n = len(keep)
        mids = (keep[:, :2] + keep[:, 2:]) / 2.0
        lens = np.array([math.hypot(s[2] - s[0], s[3] - s[1]) for s in keep])

        bin_w = max(4.0, self.ransac_residual_threshold)
        iters = max(self.ransac_iters, 8)

        # 向量化 RANSAC：一次采样 iters 对段，批量计算所有段到各候选直线的距离
        rng = np.random.default_rng(int(dir_ang * 10))
        pairs = rng.choice(n, size=(iters, 2), replace=True)
        d = mids[pairs[:, 1]] - mids[pairs[:, 0]]                       # (iters,2)
        norms = np.hypot(d[:, 0], d[:, 1])                              # (iters,)
        ok = norms > 1e-6
        nvec = np.zeros((iters, 2), dtype=np.float64)
        nvec[ok] = np.stack([-d[ok, 1] / norms[ok], d[ok, 0] / norms[ok]], axis=1)
        p0 = mids[pairs[:, 0]]                                          # (iters,2)

        diff1 = keep[:, None, :2] - p0[None, :, :]                      # (n,iters,2)
        d1 = np.abs(diff1[..., 0] * nvec[None, :, 0] + diff1[..., 1] * nvec[None, :, 1])
        diff2 = keep[:, None, 2:] - p0[None, :, :]
        d2 = np.abs(diff2[..., 0] * nvec[None, :, 0] + diff2[..., 1] * nvec[None, :, 1])
        mask = (d1 < bin_w) & (d2 < bin_w)                              # (n,iters)
        scores = np.where(ok, (mask * lens[:, None]).sum(axis=0), 0.0)  # (iters,)
        best_i = int(np.argmax(scores))
        if scores[best_i] <= 0:
            return None
        best_mask = mask[:, best_i]

        in_keep = keep[best_mask]

        # 1) 一致集粗 PCA：确定线位置与方向
        pts0 = np.concatenate([in_keep[:, :2], in_keep[:, 2:]], axis=0)
        mean0 = pts0.mean(axis=0)
        centered0 = pts0 - mean0
        _, _, vh0 = np.linalg.svd(centered0, full_matrices=False)
        dir0 = vh0[0]
        nvec0 = np.array([-dir0[1], dir0[0]])

        # 2) 扩展收集：方向簇内两端点到粗拟合线距离 < extend_w 的段（含白线另一侧边缘）
        extend_w = bin_w * 3.0
        d1 = np.abs((keep[:, :2] - mean0) @ nvec0)
        d2 = np.abs((keep[:, 2:] - mean0) @ nvec0)
        ext_mask = (d1 < extend_w) & (d2 < extend_w)
        ext_keep = keep[ext_mask]
        if len(ext_keep) < 2:
            ext_keep = in_keep

        # 3) 加权 PCA：段长加权（两端点各享段长一半），质心即中线上一点
        ext_lens = np.array([math.hypot(s[2] - s[0], s[3] - s[1]) for s in ext_keep])
        pts = np.concatenate([ext_keep[:, :2], ext_keep[:, 2:]], axis=0)
        w = np.concatenate([ext_lens, ext_lens]) * 0.5
        if w.sum() < 1e-9:
            return None
        w = w / w.sum()
        mean = (pts * w[:, None]).sum(axis=0)
        centered = pts - mean
        cov = (centered * w[:, None]).T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        idx = np.argsort(eigvals)[::-1]
        direction = eigvecs[:, idx[0]]
        if direction @ dir0 < 0:
            direction = -direction
        nvec = np.array([-direction[1], direction[0]])
        n_proj = centered @ nvec
        t_proj = centered @ direction

        # 4) PCA 宽度（段端点法向对称分位数，作为无白带校正时的兜底）
        p5 = float(np.percentile(n_proj, 5))
        p95 = float(np.percentile(n_proj, 95))
        half_width = max(self.mask_half_width, max(abs(p5), abs(p95)) + 1.0)

        # 5) 像素级白带校正：白带中心 -> 中线，白带宽度 -> 真实粗线宽度。
        #    优先用段覆盖范围采样；段范围样本不足（<5，如 5D0AE877 段少）时，
        #    改用向两端各延伸「剩余图像空间的一半」的范围，覆盖线段稀疏处的白线
        if up_hsv is not None and field_mask is not None and v_min is not None:
            t_lo0, t_hi0 = float(t_proj.min()), float(t_proj.max())
            band = self._correct_by_white_band(
                up_hsv, field_mask, v_min, mean, direction, (t_lo0, t_hi0))
            if band is None:
                h_img, w_img = up_hsv.shape[:2]
                ts_list = []
                if abs(direction[0]) > 1e-9:
                    ts_list.append((0.0 - mean[0]) / direction[0])
                    ts_list.append((w_img - 1.0 - mean[0]) / direction[0])
                if abs(direction[1]) > 1e-9:
                    ts_list.append((0.0 - mean[1]) / direction[1])
                    ts_list.append((h_img - 1.0 - mean[1]) / direction[1])
                if len(ts_list) >= 2:
                    t_lo_b, t_hi_b = min(ts_list), max(ts_list)
                    t_lo = t_lo0 - 0.5 * (t_lo0 - t_lo_b)
                    t_hi = t_hi0 + 0.5 * (t_hi_b - t_hi0)
                    band = self._correct_by_white_band(
                        up_hsv, field_mask, v_min, mean, direction, (t_lo, t_hi))
            if band is not None:
                mean, direction, half_width = band
                nvec = np.array([-direction[1], direction[0]])
                t_proj = (pts - mean) @ direction
                n_proj = (pts - mean) @ nvec

        p_min = mean + t_proj.min() * direction
        p_max = mean + t_proj.max() * direction

        return {
            'segments': ext_keep,
            'p_min': p_min,
            'p_max': p_max,
            'mean': mean,
            'direction': direction,
            'score': scores[best_i],
            'half_width': half_width,
        }

    # ---------- 白带校正：沿拟合线法向扫描白色像素带，取白带中心/宽度 ----------
    def _correct_by_white_band(self, up_hsv, field_mask, v_min, mean, direction, t_range):
        """
        检测段多来自白线的单侧边缘（LSD 边缘检测），导致线段 PCA 中线贴边。
        沿拟合线主方向逐采样点做法向扫描，统计白色像素带（V 高 S 低 且在场内）：
          - 白带主连续段中心（中位数）-> 校正中线位置（居中于粗线）
          - 前 50% 窄宽度（高平行度采样段）-> 真实粗线宽度
        t_range: (t_lo, t_hi) 主方向采样范围（覆盖整条线，避免段少时样本不足）
        返回 (校正后中线点, 方向, 半宽) 或 None
        """
        H, W = up_hsv.shape[:2]
        nvec = np.array([-direction[1], direction[0]])
        cap = max(12.0, 0.12 * min(H, W))
        V = up_hsv[:, :, 2].astype(np.float32)
        S = up_hsv[:, :, 1].astype(np.float32)

        t_lo, t_hi = float(t_range[0]), float(t_range[1])
        span = t_hi - t_lo
        if span < 1e-6:
            return None

        n_samples = self.band_n_samples
        step = self.band_step
        n_steps = int(cap)

        # 向量化：采样点矩阵 + 法向偏移矩阵，一次性算白色掩码
        ts = np.linspace(t_lo - 0.05 * span, t_hi + 0.05 * span, n_samples)
        offs = np.arange(-n_steps, n_steps + 1, step)
        Ps = mean[None, :] + ts[:, None] * direction[None, :]            # (S,2)
        Qs = Ps[:, None, :] + offs[None, :, None] * nvec[None, None, :]     # (S,O,2)
        X = np.round(Qs[..., 0]).astype(np.int64)
        Y = np.round(Qs[..., 1]).astype(np.int64)
        valid = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
        white = np.zeros(Qs.shape[:2], dtype=bool)
        ys, xs = Y[valid], X[valid]
        sv, ov = np.where(valid)
        white[sv, ov] = (field_mask[ys, xs] != 0) & (V[ys, xs] > v_min) & (S[ys, xs] < self.white_s_max)

        offsets = []
        widths = []
        for s in range(n_samples):
            wi = offs[white[s]]
            if len(wi) < 2:
                continue
            # 主连续白带段：忽略散布的孤立白点（弧线/草纹噪声）
            gaps = np.diff(wi)
            breaks = np.where(gaps > step * 2)[0]
            segs_ = np.split(wi, breaks + 1)
            best_seg = max(segs_, key=len)
            if len(best_seg) < 2:
                continue
            offsets.append(float(best_seg.mean()))
            widths.append(float(best_seg[-1] - best_seg[0]))
        if len(offsets) < 5:
            return None

        # 高平行度采样段：按白带宽度升序，取前 50% 窄（白带窄且与线方向一致）
        # 的采样点同时用于 中心校正 与 宽度估计。
        # 遮挡（球员）/弧线/草纹处的宽白带采样点被排除，避免污染中线与宽度。
        order = np.argsort(np.asarray(widths))
        k = max(int(len(order) * 0.5), 1)
        sel = order[:k]
        mean_off = float(np.median(np.asarray(offsets)[sel]))
        corrected_mean = mean + mean_off * nvec
        half_width = max(self.mask_half_width,
                         float(np.median(np.asarray(widths)[sel])) / 2.0 + 1.0)
        return corrected_mean, direction, half_width

    # ---------- 直线采样：延伸到图像边界 ----------
    def _sample_line_to_border(self, shape, p_min, p_max, direction):
        h, w = shape[:2]
        p_min = p_min.astype(np.float64)
        p_max = p_max.astype(np.float64)
        direction = direction.astype(np.float64)
        norm = math.hypot(direction[0], direction[1])
        if norm < 1e-9:
            return None
        direction = direction / norm

        # 直线参数：过 p_min，方向 direction，求与四条边的交点参数 t
        ts = []
        if abs(direction[0]) > 1e-9:
            ts.append((0.0 - p_min[0]) / direction[0])          # x=0
            ts.append((w - 1.0 - p_min[0]) / direction[0])      # x=w-1
        if abs(direction[1]) > 1e-9:
            ts.append((0.0 - p_min[1]) / direction[1])          # y=0
            ts.append((h - 1.0 - p_min[1]) / direction[1])      # y=h-1
        if len(ts) < 2:
            return None
        t0, t1 = min(ts), max(ts)

        p0 = p_min + t0 * direction
        p1 = p_min + t1 * direction

        length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n_pts = max(int(length * self.n_pts_per_pix), 2)
        t = np.linspace(0, 1, n_pts)
        pts = (1 - t).reshape(-1, 1) * p0 + t.reshape(-1, 1) * p1
        return pts.astype(np.float32)

    # ---------- 宽度估计：优先用 PCA 法向宽度，否则回退到距离中位数 ----------
    def _estimate_width(self, line_result):
        if line_result is None:
            return self.mask_half_width
        if 'half_width' in line_result:
            return line_result['half_width']
        pts = np.concatenate([line_result['segments'][:, :2], line_result['segments'][:, 2:]], axis=0)
        direction = line_result['direction']
        mean = line_result['mean']
        nvec = np.array([-direction[1], direction[0]])
        dist = np.abs((pts - mean) @ nvec)
        half = float(np.percentile(dist, 50))
        return max(self.mask_half_width, half + 1.0)

    # ---------- 粗线 mask ----------
    def _build_band_mask(self, shape, sample_points, half_width):
        h, w = shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if sample_points is None or len(sample_points) < 2:
            return mask

        p_first = sample_points[0]
        p_last = sample_points[-1]
        dx, dy = p_last - p_first
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return mask

        u = np.array([dx / norm, dy / norm])
        n = np.array([-u[1], u[0]])

        top = sample_points[0] - u * 5.0
        bot = sample_points[-1] + u * 5.0
        poly = np.array([
            top + half_width * n,
            bot + half_width * n,
            bot - half_width * n,
            top - half_width * n,
        ], dtype=np.float32)
        cv2.fillPoly(mask, [poly.astype(np.int32)], 255)
        return mask

    # ---------- 直线选择：方向偏好（竖直中间线优先）+ 投影一致集得分 ----------
    def _best_line(self, segments, dirs, shape=None, up_hsv=None, field_mask=None, v_min=None):
        cands = []
        for dir_ang in dirs:
            res = self._line_from_direction(segments, dir_ang, up_hsv, field_mask, v_min)
            if res is not None:
                res['span'] = self._line_span(res)
                # 竖直方向偏好：球场中间线（中线）通常是竖直的，
                # 对 80-100° 的候选加权，避免被顶部/底部水平边线干扰压过；
                # 倾斜直线（如 5D0AE877 的 ~70° 斜线）不受影响，按原始得分比较
                if 80.0 <= dir_ang <= 100.0:
                    res['eff_score'] = res['score'] * 2.0
                else:
                    res['eff_score'] = res['score']
                cands.append(res)
        if not cands:
            return None
        cands.sort(key=lambda c: (c['eff_score'], c['span']), reverse=True)
        return cands[0]

    @staticmethod
    def _line_span(line_result):
        """直线一致集的覆盖跨度（沿主方向的像素长度）"""
        if line_result is None:
            return 0.0
        p_min = line_result['p_min']
        p_max = line_result['p_max']
        return float(math.hypot(p_max[0] - p_min[0], p_max[1] - p_min[1]))

    # ---------- 竖直亮带兜底（LSD/Hough 均检不出竖直白线段时，按列投影定位） ----------
    def _vertical_band_fallback(self, up_hsv, field_mask, v_min):
        H, W = up_hsv.shape[:2]
        V = up_hsv[:, :, 2].astype(np.float32)
        S = up_hsv[:, :, 1].astype(np.float32)
        wm = ((V > v_min) & (S < self.white_s_max) & (field_mask > 0)).astype(np.float32)
        col_sum = wm.sum(axis=0)
        smooth = cv2.GaussianBlur(col_sum[None, :].astype(np.float32), (1, 21), 0)[0]

        peak = int(np.argmax(smooth))
        if smooth[peak] < 0.15 * H:
            return None
        half = smooth[peak] / 2.0
        left = peak
        right = peak
        while left > 0 and smooth[left] > half:
            left -= 1
        while right < W - 1 and smooth[right] > half:
            right += 1
        half_w = (right - left) / 2.0 + 2.0

        mask = np.zeros((H, W), dtype=np.uint8)
        x0 = max(0, int(round(peak - half_w)))
        x1 = min(W, int(round(peak + half_w)) + 1)
        mask[:, x0:x1] = 255
        return mask

    # ---------- 主流程 ----------
    def detect(self, image_bgr):
        """
        输入: cv2 读到的 BGR 图像 (H, W, 3)
        输出: uint8 二值 mask (0/255)，白线粗线区域为 255；
              未检测到白线时返回全零 mask。
        """
        if image_bgr is None:
            raise ValueError("image is None")

        # 1. 升采样（仅极小图保底升采样，原图直测为主）
        up_img, up_scale = self._upscale(image_bgr, self.min_short_edge)
        H, W = up_img.shape[:2]
        up_hsv = cv2.cvtColor(up_img, cv2.COLOR_BGR2HSV)
        up_gray = self._preprocess_gray(up_img)   # CLAHE 整图一次，供所有条带复用

        # 白色先验亮度阈值：自适应取全图 V 分位数（各图亮度差异大）
        v_min = self.white_v_min if self.white_v_min is not None else \
            max(150.0, float(np.percentile(up_hsv[:, :, 2], 85)))

        # 2. 球场分割（整图）
        field_mask = self._soccer_field_segmentation(up_img)

        # 3. 分段 + 逐条带检测（对应 SoccerLSD 逐段 _lsd_ocv_backend，复用整图灰度）
        seg_h = math.ceil(H / self.step)
        all_segments = []
        for i in range(self.step):
            y0 = i * seg_h
            y1 = min(H, y0 + seg_h)
            if y1 - y0 <= 0:
                continue
            roi_gray = up_gray[y0:y1, :]
            roi_mask = field_mask[y0:y1, :]
            roi_hsv = up_hsv[y0:y1, :]
            segs = self._lsd_detect_in_roi(roi_gray, roi_mask, roi_hsv, v_min)
            for seg in segs:
                x1, yy1, x2, yy2 = seg
                all_segments.append([x1, yy1 + y0, x2, yy2 + y0])  # 条带坐标 -> 原图坐标
        all_segments = np.asarray(all_segments, dtype=np.float32) if len(all_segments) else \
            np.zeros((0, 4), dtype=np.float32)

        # 4. 选线（候选方向 + 共线一致集）
        dirs = self._candidate_directions(all_segments)
        best = self._best_line(all_segments, dirs, shape=up_img.shape,
                               up_hsv=up_hsv, field_mask=field_mask, v_min=v_min)

        # 5. Hough 兜底（默认关闭，测试证明对质量无贡献且 Canny 较慢）：
        #    白色段过少、无强直线、或最佳直线覆盖跨度不足时补充线段
        need_hough = self.use_hough_fallback and (
            len(all_segments) < self.hough_min_lines
            or best is None
            or best['score'] < self.min_inlier_len
            or self._line_span(best) < 0.5 * min(H, W))
        if need_hough:
            hough_segments = []
            for i in range(self.step):
                y0 = i * seg_h
                y1 = min(H, y0 + seg_h)
                if y1 - y0 <= 0:
                    continue
                segs = self._hough_detect_in_roi(
                    up_gray[y0:y1, :], field_mask[y0:y1, :], up_hsv[y0:y1, :], v_min)
                for seg in segs:
                    x1, yy1, x2, yy2 = seg
                    hough_segments.append([x1, yy1 + y0, x2, yy2 + y0])
            if hough_segments:
                hough_segments = np.asarray(hough_segments, dtype=np.float32)
                all_segments = np.concatenate([all_segments, hough_segments], axis=0)
                # 仅 hough 补充后重新选线；否则沿用第 4 步的 best（避免重复计算）
                dirs = self._candidate_directions(all_segments)
                best = self._best_line(all_segments, dirs, shape=up_img.shape,
                                       up_hsv=up_hsv, field_mask=field_mask, v_min=v_min)

        if len(all_segments) == 0:
            return self._rescale_mask(np.zeros((H, W), dtype=np.uint8), up_scale)

        # 6. 分段端点拼接（cluster_line_segments，可选）。
        #    该实现为纯 Python 循环，段数多时耗时长，v6 为提速默认跳过（共线一致集已足够）
        if getattr(self, 'use_cluster', False) and len(all_segments) >= 2:
            try:
                line_lst = cluster_line_segments(all_segments, dist_thresh=5.0)
                all_segments = np.concatenate(
                    [np.asarray(l).reshape(-1, 4) for l in line_lst], axis=0
                ).astype(np.float32)
            except Exception:
                pass

        # 7. 竖直亮带兜底：最佳拟合线接近纯水平（±15°）说明竖直白线未被线段检测检出
        #    （如 2222222 这类整体偏亮的低质量图），按列投影定位竖直白亮带。
        #    列投影有强度门槛，找不到强竖直带时返回 None，仍沿用 best 结果。
        if best is not None:
            p0 = best['p_min']
            p1 = best['p_max']
            line_ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 180
            if line_ang <= 15.0 or line_ang >= 165.0:
                band = self._vertical_band_fallback(up_hsv, field_mask, v_min)
                if band is not None:
                    return self._rescale_mask(band, up_scale)

        if best is None or best['score'] < self.min_inlier_len:
            return self._rescale_mask(np.zeros((H, W), dtype=np.uint8), up_scale)

        # 8. 直线采样（延伸到图像边界）+ 宽度估计 + 粗线 mask
        sample_points = self._sample_line_to_border(
            up_img.shape, best['p_min'], best['p_max'], best['direction'])
        if sample_points is None:
            return self._rescale_mask(np.zeros((H, W), dtype=np.uint8), up_scale)
        half_width = self._estimate_width(best)
        mask = self._build_band_mask(up_img.shape, sample_points, half_width)

        # 9. 坐标缩回原图
        return self._rescale_mask(mask, up_scale)

    @staticmethod
    def _rescale_mask(mask, up_scale):
        if abs(up_scale - 1.0) < 1e-6:
            return mask
        h, w = int(round(mask.shape[0] / up_scale)), int(round(mask.shape[1] / up_scale))
        return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def main():
    input_dir = "images2"
    output_dir = "result"
    os.makedirs(output_dir, exist_ok=True)

    img_names = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(".png"))
    if not img_names:
        print(f"[提示] {input_dir} 下没有 png 文件")
        return

    detector = WhiteLineDetector()

    for img_name in img_names:
        img_path = os.path.join(input_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"[跳过] 无法读取: {img_path}")
            continue
        H, W = img.shape[:2]

        mask = detector.detect(img)

        area = int((mask > 0).sum())
        x, y, bw, bh = cv2.boundingRect(mask) if area > 0 else (0, 0, 0, 0)
        print(f"{img_name}: size={W}x{H}, mask_area={area}, "
              f"mask_bbox=({x}, {y}, {bw}, {bh})")

        base = os.path.splitext(img_name)[0]

        # 保存 mask
        mask_path = os.path.join(output_dir, base + "_white_line_mask.png")
        cv2.imwrite(mask_path, mask)

        # 叠加可视化（红色半透明粗线）
        alpha = 0.4
        overlay = img.copy()
        overlay[mask > 0] = (overlay[mask > 0] * (1 - alpha) + np.array([0, 0, 255]) * alpha).astype(np.uint8)
        overlay_path = os.path.join(output_dir, base + "_white_line_overlay.png")
        cv2.imwrite(overlay_path, overlay)


if __name__ == "__main__":
    main()
