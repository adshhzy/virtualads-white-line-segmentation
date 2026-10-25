import os.path

import cv2
import numpy as np
import math
import time
from .lsd import WhiteLineDetector
from loguru import logger

# ============ 默认参数 ============
MAX_TILT_FROM_VERTICAL = 30.0   # 允许偏离竖直线 ±30°
HOUGH_THRESHOLD        = 60
MIN_LINE_LENGTH        = 40
MAX_LINE_GAP           = 15
BAND_PAD               = 2      # 带状两侧额外扩展像素
FEATHER_PX             = 8      # 羽化过渡宽度
FEATHER_MAX_ALPHA      = 0.3    # 羽化区域最大不透明度


def _line_angle_deg(p1, p2):
    """返回线段角度，归一化到 [0, 180)"""
    ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
    return ang % 180


def _is_near_vertical(p1, p2, max_tilt=MAX_TILT_FROM_VERTICAL):
    """判断线段是否接近竖直（偏离竖直方向不超过 max_tilt 度）"""
    ang = _line_angle_deg(p1, p2)
    return abs(ang - 90) <= max_tilt


def _fit_line_with_width(segments, use_all_pixels=True, center_ratio=0.7):
    """
    对一组线段做 PCA 拟合，返回:
      p1, p2       : 拟合线段的两个端点
      direction    : 单位主方向 (dx, dy)
      normal       : 单位法向   (nx, ny)
      mean         : 质心
      t_range      : 沿主方向的投影范围 (t_min, t_max)
      n_range      : 沿法向的投影范围 (n_min, n_max)
      width        : 法向宽度 = n_max - n_min （只取靠近中线的 center_ratio 比例点计算）

    center_ratio : 用于计算宽度的中心点比例，默认 0.7 表示只取法向距离
                   最靠近中线的 70% 点。设为 1.0 等价于使用全部点。
    """
    if not segments:
        return None

    pts = []
    for (a, b) in segments:
        x1, y1 = a
        x2, y2 = b
        if use_all_pixels:
            n = max(int(max(abs(x2 - x1), abs(y2 - y1))) + 1, 2)
            xs = np.linspace(x1, x2, n)
            ys = np.linspace(y1, y2, n)
            pts.extend(zip(xs, ys))
        else:
            pts.append((x1, y1))
            pts.append((x2, y2))

    pts = np.asarray(pts, dtype=np.float64)
    mean = pts.mean(axis=0)
    centered = pts - mean

    # ---- 第一次 PCA：确定主方向 ----
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    normal = np.array([-direction[1], direction[0]])

    # ---- 沿法向投影，取靠近中线的 center_ratio 点 ----
    n_all = centered @ normal
    order = np.argsort(np.abs(n_all))
    k = max(int(len(pts) * center_ratio), 2)   # 至少保留 2 个点
    keep_idx = order[:k]
    pts_c = pts[keep_idx]
    centered_c = pts_c - mean

    # ---- 第二次 PCA：用中心点重新拟合方向与范围 ----
    _, _, vh_c = np.linalg.svd(centered_c, full_matrices=False)
    direction = vh_c[0]
    normal = np.array([-direction[1], direction[0]])

    t = centered_c @ direction
    n_proj = centered_c @ normal
    t_min, t_max = float(t.min()), float(t.max())
    n_min, n_max = float(n_proj.min()), float(n_proj.max())

    p1 = mean + t_min * direction
    p2 = mean + t_max * direction

    return {
        'p1': tuple(np.round(p1).astype(int)),
        'p2': tuple(np.round(p2).astype(int)),
        'direction': direction,
        'normal': normal,
        'mean': mean,
        't_range': (t_min, t_max),
        'n_range': (n_min, n_max),
        'width': n_max - n_min,
    }


def _build_band_poly(shape, fit, extend=True, pad=0):
    """根据 PCA 拟合结果生成带状多边形的四个角点"""
    H, W = shape[:2]
    mean = fit['mean']
    direction = fit['direction']
    normal = fit['normal']
    t_min, t_max = fit['t_range']
    n_min, n_max = fit['n_range']

    if extend:
        # 沿主方向延伸到图像四角 / 四边，保证覆盖到边界
        ts = []
        for edge_pt in [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1),
                        (0, mean[1]), (W - 1, mean[1]),
                        (mean[0], 0), (mean[0], H - 1)]:
            v = np.array(edge_pt, dtype=np.float64) - mean
            ts.append(float(v @ direction))
        t_min_ext, t_max_ext = min(ts), max(ts)
        span = t_max_ext - t_min_ext
        t_min_ext -= 0.05 * span
        t_max_ext += 0.05 * span
    else:
        t_min_ext, t_max_ext = t_min, t_max

    n_min_ext = n_min - pad
    n_max_ext = n_max + pad

    poly = np.array([
        mean + t_min_ext * direction + n_min_ext * normal,
        mean + t_min_ext * direction + n_max_ext * normal,
        mean + t_max_ext * direction + n_max_ext * normal,
        mean + t_max_ext * direction + n_min_ext * normal,
    ], dtype=np.float32)
    return poly


def _feather_mask(mask, feather_px=FEATHER_PX, mode='distance'):
    """
    对二值 mask 做边缘羽化，返回 float32 的 alpha 图，范围 [0, 1]。
    """
    if mode == 'blur':
        k = feather_px * 2 + 1
        return cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (k, k), 0)

    dist = cv2.distanceTransform((mask > 0).astype(np.uint8),
                                 cv2.DIST_L2, 5)
    alpha = np.clip(dist / float(max(feather_px, 1)), 0.0, 1.0)
    if feather_px > 0:
        k = max(3, feather_px | 1)
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    return alpha.astype(np.float32)


def extract_vertical_band_mask(
    img,
    max_tilt=MAX_TILT_FROM_VERTICAL,
    hough_threshold=HOUGH_THRESHOLD,
    min_line_length=MIN_LINE_LENGTH,
    max_line_gap=MAX_LINE_GAP,
    band_pad=BAND_PAD,
    feather_px=FEATHER_PX,
    feather_max_alpha=FEATHER_MAX_ALPHA,
    canny_low=30,
    canny_high=50,
    return_debug=False,
):
    """
    输入: cv2 读到的 BGR 图像 (H, W, 3)
    输出: float32 mask, 范围 [0, 1]，表示检测到的竖直带状区域

    return_debug=True 时额外返回 debug dict:
        {
            'all_segments': [...],
            'vertical_segments': [...],
            'fit': fit,
            'band_poly': poly,
            'ext_p1': ..., 'ext_p2': ...,
        }
    """
    if img is None:
        raise ValueError("img 为空")

    H, W = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, canny_low, canny_high, apertureSize=3)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    # print(f"len lines = {len(lines)}")

    if lines is None or len(lines) < 5:
        # 兜底：用更宽松的 Canny 再试一次
        edges = cv2.Canny(gray, max(1, canny_low // 3), max(2, canny_high // 2.5),
                          apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=hough_threshold,
            minLineLength=min_line_length,
            maxLineGap=max_line_gap,
        )

    # print(f"len lines = {len(lines)}")

    if lines is None:
        zero = np.zeros((H, W), dtype=np.float32)
        if return_debug:
            return zero, {'all_segments': [], 'vertical_segments': [], 'fit': None}
        return zero

    all_segments = [((int(l[0][0]), int(l[0][1])),
                     (int(l[0][2]), int(l[0][3]))) for l in lines]

    vertical_segments = [s for s in all_segments
                         if _is_near_vertical(s[0], s[1], max_tilt)]

    if not vertical_segments:
        zero = np.zeros((H, W), dtype=np.float32)
        if return_debug:
            return zero, {'all_segments': all_segments,
                          'vertical_segments': [], 'fit': None}
        return zero

    fit = _fit_line_with_width(vertical_segments, use_all_pixels=False)
    if fit is None:
        zero = np.zeros((H, W), dtype=np.float32)
        if return_debug:
            return zero, {'all_segments': all_segments,
                          'vertical_segments': vertical_segments, 'fit': None}
        return zero

    # 生成带状二值 mask
    band_mask = np.zeros((H, W), dtype=np.uint8)
    poly = _build_band_poly(img.shape, fit, extend=True, pad=band_pad)
    cv2.fillPoly(band_mask, [poly.astype(np.int32)], 255)

    # 羽化 -> float32 alpha [0, 1]
    alpha = _feather_mask(band_mask, feather_px=feather_px, mode='distance')

    # 按最大不透明度缩放
    alpha *= float(feather_max_alpha)

    return alpha


def project_3d_to_2d(K, w2c, coord3d):
    """
    将3D点投影到2D图像坐标
    """
    coord3d = np.array(coord3d)  # coord3d: tl, tr, bl, br
    coord3d = np.concatenate((coord3d, np.ones((coord3d.shape[0], 1))), axis=-1)

    dst_pt2d = K @ w2c[:3] @ coord3d.T
    dst_pt2d = dst_pt2d.T
    dst_pt2d = dst_pt2d[:, :-1] / dst_pt2d[:, -1:]

    return dst_pt2d


def get_center_vertical_white_line_mask_v2(frame, K, w2c):
    line_kp_all = [[[52.5, 24.85, 0], [52.5, 43.15, 0]], [[16.5, 26.68, 0], [16.5, 41.31, 0]],
                   [[88.5, 26.68, 0], [88.5, 41.31, 0]]]
    line_mask_dict_list = []
    for i in range(len(line_kp_all)):
        line_kp = line_kp_all[i]
        line_kp = [[x - 52.5, y - 34, z] for x, y, z in line_kp]
        dst_pt2d = project_3d_to_2d(K, w2c, line_kp)
        dst_pt2d = dst_pt2d.astype(np.int32)
        x_expand = 50
        y_expand = 70
        x1, y1, x2, y2 = min(dst_pt2d[:, 0]) - x_expand, min(dst_pt2d[:, 1]) - y_expand, max(
            dst_pt2d[:, 0]) + x_expand, max(dst_pt2d[:, 1]) + y_expand
        x1 = max(0, min(x1, 1920))
        x2 = max(0, min(x2, 1920))
        y1 = max(0, min(y1, 1080))
        y2 = max(0, min(y2, 1080))

        line_area = frame[y1:y2, x1:x2]
        if line_area.shape[0] == 0 or line_area.shape[1] == 0:
            continue
        mask = extract_vertical_band_mask(line_area)
        mask = (mask * 255).astype(np.uint8)
        line_mask_dict_list.append({'bbox': [x1, y1, x2, y2], 'mask': mask})
    return line_mask_dict_list


def get_center_vertical_white_line_mask_v3(frame, K, w2c):
    line_kp_all = [[[52.5, 24.85, 0], [52.5, 43.15, 0]], [[16.5, 26.68, 0], [16.5, 41.31, 0]],
                   [[88.5, 26.68, 0], [88.5, 41.31, 0]]]
    line_mask_dict_list = []
    detector = WhiteLineDetector()
    for i in range(len(line_kp_all)):
        line_kp = line_kp_all[i]
        line_kp = [[x - 52.5, y - 34, z] for x, y, z in line_kp]
        dst_pt2d = project_3d_to_2d(K, w2c, line_kp)
        dst_pt2d = dst_pt2d.astype(np.int32)
        x_expand = 50
        y_expand = 70
        x1, y1, x2, y2 = min(dst_pt2d[:, 0]) - x_expand, min(dst_pt2d[:, 1]) - y_expand, max(
            dst_pt2d[:, 0]) + x_expand, max(dst_pt2d[:, 1]) + y_expand
        x1 = max(0, min(x1, 1920))
        x2 = max(0, min(x2, 1920))
        y1 = max(0, min(y1, 1080))
        y2 = max(0, min(y2, 1080))

        line_area = frame[y1:y2, x1:x2]
        if line_area.shape[0] == 0 or line_area.shape[1] == 0:
            continue
        mask = detector.detect(line_area)
        mask = (mask * 255).astype(np.uint8)
        line_mask_dict_list.append({'bbox': [x1, y1, x2, y2], 'mask': mask})
    return line_mask_dict_list


# old version of middle line segment:
def get_center_vertical_white_line_mask(frame, K, w2c, white_threshold_list):
    line_kp_all = [[[52.5, 24.85, 0], [52.5, 43.15, 0]], [[16.5, 26.68, 0], [16.5, 41.31, 0]], [[88.5, 26.68, 0], [88.5, 41.31, 0]]]
    line_mask_dict_list = []
    for i in range(len(line_kp_all)):
        line_kp = line_kp_all[i]
        line_kp = [[x - 52.5, y - 34, z] for x, y, z in line_kp]
        dst_pt2d = project_3d_to_2d(K, w2c, line_kp)
        dst_pt2d = dst_pt2d.astype(np.int32)
        x_expand = 50
        y_expand = 15
        x1, y1, x2, y2 = min(dst_pt2d[:, 0])-x_expand, min(dst_pt2d[:, 1])-y_expand, max(dst_pt2d[:, 0])+x_expand, max(dst_pt2d[:, 1])+y_expand
        x1 = max(0, min(x1, 1920))
        x2 = max(0, min(x2, 1920))
        y1 = max(0, min(y1, 1080))
        y2 = max(0, min(y2, 1080))

        line_area = frame[y1:y2, x1:x2]
        if line_area.shape[0] == 0 or line_area.shape[1] == 0:
            continue
        # hsv = cv2.cvtColor(line_area, cv2.COLOR_BGR2HSV)
        # h, s, v = cv2.split(hsv)
        # is_white = (s < white_threshold_list[i])
        b, g, r = cv2.split(line_area)
        is_white = (b > white_threshold_list[i]) & (g > white_threshold_list[i]) & (r > white_threshold_list[i])

        mask = is_white.astype(np.uint8)

        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        # stats[:, cv2.CC_STAT_AREA] 是每个连通域的面积，第0个是背景
        min_area = 20  # 最小面积阈值，按实际场景调整
        clean_mask = np.zeros_like(mask)
        for label in range(1, num_labels):  # 从1开始跳过背景
            if stats[label, cv2.CC_STAT_AREA] >= min_area:
                clean_mask[labels == label] = 1

        line_mask_dict_list.append({'bbox': [x1, y1, x2, y2], 'mask': clean_mask})

    return line_mask_dict_list


# 场边广告过滤广告后/广告前物体
def filter_box_with_side_ad_border(K, w2c, bbox_list, frame, index):
    ad_border = [[-55, -41, 0], [55, -41, 0]]
    [[x1, y1], [x2, y2]] = project_3d_to_2d(K, w2c, ad_border)
    k = (y2 - y1) / (x2 - x1)
    b = y1 - k * x1
    res_bbox_list = []
    for bbox in bbox_list:
        x1, y1, x2, y2 = bbox
        y1_ = k * x1 + b
        y2_ = k * x2 + b
        if y1_ < y2 and y2_ < y2:
            res_bbox_list.append(bbox)
    return res_bbox_list


class WarmupWhiteLineThresholdDetector:
    def __init__(self, positions=None, th_range=None, margin=5, margin2=25, weight_k=10, max_n=100, save_path=None):
        self.positions = [[30, 33], [31, 34], [32, 35]] if positions is None else positions  # 全局点序号
        self.th_range = list(range(100, 220, 5)) if th_range is None else th_range
        self.margin = margin
        self.margin2 = margin2
        self.weight_k = weight_k
        self.max_n = max_n
        self.collector = [[] for _ in range(len(self.positions))]
        self.save_path = "tmp/white_line_thresholds.npy" if save_path is None else save_path
        self.total_collects = 0

    def find_best_th(self, img, p1, p2):
        """
        依据目标线段 (p1,p2) 与 margin 宽度，自动选择白线阈值。

        思路：
          1. 根据 p1/p2 旋转图像，使目标线段竖直
          2. 画两个矩形框：
               mask1：参与判断的区域框（margin + 10px）
               mask2：白线所在大致区域框（即 margin）
          3. 对每个阈值 th 统计旋转图上：
               r2   = mask2 内白色占比（白线应在其中，尽量大）
               rring= mask1 - mask2 环形区域内白色占比（白线不应越出 mask2，尽量小）
          4. score = r2 - k * rring，取 score 最大的阈值
        """
        p1 = np.asarray(p1, dtype=np.float64)
        p2 = np.asarray(p2, dtype=np.float64)
        H, W = img.shape[:2]

        # 1) 旋转图像，使目标线段竖直
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        rot_ang = math.degrees(math.atan2(-dx, dy))
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), rot_ang, 1.0)
        rot_img = cv2.warpAffine(img, M, (W, H), borderValue=(0, 0, 0))
        p1r = M @ np.array([p1[0], p1[1], 1.0])
        p2r = M @ np.array([p2[0], p2[1], 1.0])
        cx = (p1r[0] + p2r[0]) / 2.0
        cy = (p1r[1] + p2r[1]) / 2.0
        half = abs(p2r[1] - p1r[1]) / 2.0

        # 2) 两个矩形框
        ys, xs = np.mgrid[0:H, 0:W]
        mask2 = (np.abs(xs - cx) <= self.margin) & (np.abs(ys - cy) <= half + self.margin)
        mask1 = (np.abs(xs - cx) <= self.margin + self.margin2) & (np.abs(ys - cy) <= half + self.margin + self.margin2)
        ring = mask1 & ~mask2
        n2 = int(mask2.sum())
        nr = int(ring.sum())
        if n2 == 0 or nr == 0:
            return self.th_range[len(self.th_range) // 2]

        b, g, r = cv2.split(rot_img)

        # 3) 遍历阈值：mask2 内白色多 + mask1-mask2 环带白色少
        best_id, best_score = -1, -1.0
        for i, th in enumerate(self.th_range):
            white = (b > th) & (g > th) & (r > th)
            r2 = int((white & mask2).sum()) / n2
            rring = int((white & ring).sum()) / nr
            score = r2 - self.weight_k * rring
            if score > best_score:
                best_score, best_id = score, i

        return self.th_range[best_id]

    def crop_with_padding(self, frame, p1, p2, padding=20):
        h, w = frame.shape[:2]

        left = int(min(p1[0], p2[0]) - padding)
        top = int(min(p1[1], p2[1]) - padding)
        right = int(max(p1[0], p2[0]) + padding)
        bottom = int(max(p1[1], p2[1]) + padding)

        # 越界裁剪
        left = max(0, left)
        top = max(0, top)
        right = min(w, right)
        bottom = min(h, bottom)

        roi = frame[top:bottom, left:right]
        return roi, (left, top, right, bottom)

    def collect(self, frame, global_pts_2d, kpid, bboxes):
        h, w = frame.shape[0], frame.shape[1]
        for i in range(len(self.positions)):
            if len(self.collector[i]) >= self.max_n:
                continue
            else:
                position = self.positions[i]
                p1 = None
                p2 = None
                for j in range(len(kpid)):
                    pid = kpid[j]
                    if pid == position[0]:
                        p1 = global_pts_2d[j]
                    if pid == position[1]:
                        p2 = global_pts_2d[j]
                if p1 is None or p2 is None:
                    continue

                # 过滤位于太边界区域
                if not (0.15 * w < (p1[0] + p2[0]) // 2 < 0.85 * w):
                    continue

                # 过滤有临近物体
                has_intersected_bbox = False
                mid_p = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
                for bbox in bboxes:
                    l, t, r, b = bbox
                    mid_b = ((l + r) / 2, (t + b) / 2)
                    dx = mid_p[0] - mid_b[0]
                    dy = mid_p[1] - mid_b[1]
                    if dx * dx + dy * dy < 100 * 100:
                        has_intersected_bbox = True
                        break
                if has_intersected_bbox:
                    continue

                crop_frame, (l, t, r, b) = self.crop_with_padding(frame, p1, p2)
                th = self.find_best_th(crop_frame, [p1[0]-l, p1[1]-t], [p2[0]-l, p2[1]-t])
                self.collector[i].append(th)

                self.total_collects += 1
                if self.total_collects % 20 == 0:
                    logger.info(f"[Segment] white line segment: current count = {[len(self.collector[a]) for a in range(len(self.collector))]}")

    def get_final_th_list(self):
        if os.path.exists(self.save_path):
            res = np.load(self.save_path).tolist()
            return res
        res = []
        for th_list in self.collector:
            res.append(np.mean(np.asarray(th_list)))
        np.save(self.save_path, np.asarray(res))
        return res
