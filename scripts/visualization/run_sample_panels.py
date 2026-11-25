"""Render the seven supplied stills using independent, unassisted tracker starts.

This is a visualization utility. It does not change detector thresholds, supply
an initial line, pass an occlusion mask, or reuse state across unrelated stills.
Requires Pillow in addition to the algorithm's normal dependencies.
"""

from pathlib import Path as _ScriptPath
import sys as _script_sys

_SCRIPT_ROOT = _ScriptPath(__file__).resolve().parents[2]
if str(_SCRIPT_ROOT) not in _script_sys.path:
    _script_sys.path.insert(0, str(_SCRIPT_ROOT))

from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from white_line.fixed import FixedDetector
from white_line.local_evidence import LocalLineObserver
from experiments.legacy.observations import geometry_from_mask
from white_line.tracker import TemporalLineTracker
from experiments.evaluation.compare import _source_hashes


ROOT = Path(__file__).resolve().parents[2]
FOCUS = [
    ("7AD8ACED", (70, 190, 155, 345), "草地深浅不均 / 疑似磨损", 3),
    ("2222222", (50, 130, 135, 310), "模糊：未通过可靠性检查", 3),
    ("18075025", (0, 0, 85, 115), "球员附近：未见覆盖目标白线", 3),
    ("8AA7717B", (225, 135, 326, 197), "斜直线与弧线交汇附近", 3),
]
BG = (246, 248, 251)
INK = (30, 43, 59)
MUTED = (80, 94, 111)


def text(draw, point, value, size=22, fill=INK):
    draw.text(point, value, font=ImageFont.truetype(str(FONT), size), fill=fill)


def rgb(image):
    if image.ndim == 2:
        return np.repeat(image[:, :, None], 3, axis=2)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def overlay(image, mask, color):
    result = rgb(image)
    selected = mask != 0
    result[selected] = np.round(.48 * result[selected] + .52 * np.asarray(color)).astype(np.uint8)
    return result


def panel_triplet(record, kind, crop=None, scale=None, title=None, body_height=385):
    arrays = [rgb(record["image"]), record["band_rgb" if kind == "raw" else "band_overlay"],
              record["visible_rgb" if kind == "raw" else "visible_overlay"]]
    if crop is not None:
        x0, y0, x1, y1 = crop
        arrays = [a[y0:y1, x0:x1] for a in arrays]
    h, w = arrays[0].shape[:2]
    if scale is None:
        scale = min(350 / w, body_height / h)
    target = (max(1, round(w * scale)), max(1, round(h * scale)))
    col_w = max(370, target[0] + 24)
    width, height = col_w * 3 + 32, target[1] + 110
    sheet = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(sheet)
    result = record["result"]
    label = title or f"{record['number']:02d}  {record['short']}  |  原图 {record['image'].shape[1]}×{record['image'].shape[0]}"
    text(draw, (16, 9), label, 23)
    state = (f"{result.status} · 观测质量 {result.confidence:.3f} · geometry {cv2.countNonZero(result.geometry_band)} px"
             f" · visible {cv2.countNonZero(result.visible_mask)} px")
    if result.visibility_status == "unknown":
        state = "SEARCH / unknown：没有可靠输出；空 mask 不代表确认没有白线"
    if crop is not None:
        state = f"原图 xyxy={list(crop)}，{scale:g}× 最近邻放大；" + state.split(" · geometry")[0]
    text(draw, (16, 43), state, 17, MUTED)
    labels = ("原图", "geometry_band" + (" · 白色=填充条带" if kind == "raw" else " · 红色叠加"),
              "visible_mask" + (" · 白色=当前像素输出" if kind == "raw" else " · 绿色叠加"))
    for i, (array, label) in enumerate(zip(arrays, labels)):
        left = 16 + i * col_w
        text(draw, (left + 5, 73), label, 20)
        resized = Image.fromarray(array).resize(target, Image.Resampling.NEAREST)
        sheet.paste(resized, (left + (col_w - target[0]) // 2, 105))
    return sheet


def stack(panels, path, heading):
    width = max(panel.width for panel in panels)
    height = sum(panel.height for panel in panels) + 76 + 14 * (len(panels) - 1)
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    text(draw, (16, 9), heading, 26)
    text(draw, (16, 45), "当前代码独立冷启动；未传入初始线、运动或遮挡掩码。白/彩色区域均来自实际输出。", 17, MUTED)
    y = 76
    for panel in panels:
        image.paste(panel, ((width - panel.width) // 2, y))
        y += panel.height + 14
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "seven_sample_masks")
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    args = parser.parse_args()
    global FONT
    FONT = args.font
    if not FONT.is_file():
        raise ValueError("Pass --font with a locally installed Chinese-capable TrueType font")
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Output must be a new or empty directory")
    source = ROOT / "data" / "samples" / "jpeg"
    files = sorted(source.glob("*.jpg"))
    if len(files) != 7:
        raise ValueError("This report expects the seven supplied still images")
    output.mkdir(parents=True, exist_ok=True)
    for directory in ("originals", "geometry_band", "visible_mask", "panels", "focus", "diagnostic"):
        (output / directory).mkdir()
    config = json.loads((ROOT / "configs" / "stage12.json").read_text(encoding="utf-8"))
    cv2.setNumThreads(1)
    records, metadata = [], []
    for number, path in enumerate(files, 1):
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        detector = FixedDetector(**config["detector"])
        tracker = TemporalLineTracker(detector=detector, **config["tracker"])
        result = tracker.process(image, frame_id=0, timestamp_ms=0.)
        for mask in (result.geometry_band, result.visible_mask):
            assert mask.dtype == np.uint8 and mask.shape == image.shape[:2]
            assert np.all((mask == 0) | (mask == 255))
        assert not np.any((result.visible_mask > 0) & (result.geometry_band == 0))
        short = path.name.split(".")[0].split("-")[0]
        shutil.copyfile(path, output / "originals" / path.name)
        for name, mask in (("geometry_band", result.geometry_band), ("visible_mask", result.visible_mask)):
            cv2.imwrite(str(output / name / f"{short}.png"), mask)
        record = dict(number=number, short=short, image=image, result=result,
                      band_rgb=rgb(result.geometry_band), visible_rgb=rgb(result.visible_mask),
                      band_overlay=overlay(image, result.geometry_band, (255, 55, 70)),
                      visible_overlay=overlay(image, result.visible_mask, (20, 235, 120)))
        # Only explain a rejected candidate; never replace either actual output with it.
        diagnostic = None
        if not result.measured:
            candidate = detector.detect(image)
            seed = geometry_from_mask(candidate)
            observation = LocalLineObserver().measure(image, seed) if seed is not None else None
            cv2.imwrite(str(output / "diagnostic" / f"{short}_fixed_candidate.png"), candidate)
            diagnostic = dict(kind="Fixed STD candidate; NOT tracker geometry_band",
                              local_observation=None if observation is None else observation.to_dict(),
                              acceptance_threshold=tracker.min_confidence,
                              candidate_pixels=int(cv2.countNonZero(candidate)))
        records.append(record)
        for kind in ("raw", "overlay"):
            panel_triplet(record, kind, scale=1.).save(output / "panels" / f"{short}_{kind}_native.png")
        metadata.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             width=image.shape[1], height=image.shape[0], status=result.status,
                             measured=result.measured, confidence=result.confidence,
                             visibility_status=result.visibility_status, reason=result.reason,
                             geometry=None if result.geometry is None else result.geometry.to_dict(),
                             band_pixels=int(cv2.countNonZero(result.geometry_band)),
                             visible_pixels=int(cv2.countNonZero(result.visible_mask)), diagnostic=diagnostic))
    for kind in ("raw", "overlay"):
        for page, subset in enumerate((records[:4], records[4:]), 1):
            stack([panel_triplet(record, kind) for record in subset], output / f"{kind}_page{page}.png",
                  f"7 张实图 · {'二值 mask' if kind == 'raw' else '原图叠加'} · {page}/2")
    focused = []
    for prefix, box, label, scale in FOCUS:
        record = next(record for record in records if record["short"] == prefix)
        for kind in ("raw", "overlay"):
            panel = panel_triplet(record, kind, crop=box, scale=scale, title=f"{prefix} · {label}")
            panel.save(output / "focus" / f"{prefix}_{kind}.png")
            if kind == "overlay":
                focused.append(panel)
    stack(focused[:2], output / "focus_damage_blur.png", "重点放大 · 草地变化 / 模糊")
    stack(focused[2:], output / "focus_player_crossing.png", "重点放大 · 球员附近 / 交汇")
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), config=config,
                  source_code_sha256=_source_hashes(), renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  mode="independent unassisted cold starts, frame_id=0, timestamp_ms=0 for every image",
                  initial_geometry=None, occlusion_mask=None, motion_h=None,
                  note="No manual cleanup. No visibility ground truth. Unknown is not confirmed background.",
                  crops=[dict(image=p, bbox_xyxy=list(b), label=l, scale=s) for p, b, l, s in FOCUS], images=metadata)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for record in records:
        p = record["short"]
        rows.append(f'<article><h2>{html.escape(p)}</h2><img src="panels/{p}_overlay_native.png" alt="原图、几何和可见 mask 叠加">'
                    f'<details><summary>显示原尺寸二值 mask</summary><img src="panels/{p}_raw_native.png" alt="二值输出"></details></article>')
    focuses = ''.join(f'<img src="focus/{p}_overlay.png" alt="{html.escape(label)}"><details><summary>该局部的二值 mask</summary><img src="focus/{p}_raw.png"></details>' for p, _, label, _ in FOCUS)
    document = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>7 张实图分割输出</title>
<style>body{font:17px/1.65 system-ui,sans-serif;color:#1e2b3b;background:#f6f8fb;max-width:1250px;margin:24px auto;padding:0 20px}img{display:block;max-width:100%;height:auto;margin:12px 0}article{border-top:1px solid #ccd5df;padding:18px 0}summary{cursor:pointer}a{color:#225ea8}code{background:#e6edf4;padding:2px 5px}</style>
<h1>原图 / geometry_band / visible_mask</h1>
<p>当前代码对 7 张无关静态图分别冷启动。没有人工初始线、运动先验、遮挡掩码或手工修补。红色为几何条带，绿色为可见像素输出；展开可查看实际 0/255 二值 mask。原尺寸 PNG 保留原图像素，可用浏览器放大或单独打开图片。</p>
<p><b>模糊样例 2222222 未通过可靠性检查：</b>当前输出均为空，visibility 为 unknown；这不等于确认没有白线。额外保存的 <a href="diagnostic/2222222_fixed_candidate.png">Fixed 候选线带</a>仅供诊断，不是正式输出。</p>
<p>7 张图中未见可明确确认的球员覆盖目标白线实例；球员附近裁剪不能作为遮挡分割通过的证据。可见性仍为亮度启发式，没有人工像素标签，不能据图给出 IoU/准确率。</p>
<p><a href="report.json">参数、状态、像素数量、源码/原图哈希与裁剪坐标</a></p><h2>局部 3× 放大</h2>'''+focuses+"<h2>全部 7 张（原尺寸）</h2>"+''.join(rows)+"</html>"
    (output / "index.html").write_text(document, encoding="utf-8")
    print(json.dumps(dict(output=str(output), images=metadata), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
