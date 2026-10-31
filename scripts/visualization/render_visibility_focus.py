"""Render saved seven-image visibility evidence; never run or modify a detector.

All binary masks are copied byte-for-byte into review/raw. Composite figures use
only cropping and integer nearest-neighbor enlargement of those saved pixels.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METHODS = ("frozen_stage12", "frozen_soft_v2", "frozen_weak_v3", "new_soft", "new_soft_spatial", "new_robust")
FOCUS = (
    ("7AD", (70, 190, 155, 345), "7AD：原坐标局部"),
    ("222", (50, 130, 135, 310), "222：原坐标局部"),
    ("18075", (0, 0, 85, 115), "18075：原坐标局部"),
    ("8AA", (225, 135, 326, 197), "8AA：原坐标局部"),
    ("5D", None, "5D：细线整图"),
)
CONTEXT = "逐图独立冷启动｜未传入遮挡标注或遮挡掩码｜无像素 GT，仅供视觉审阅"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _source_path(root, value):
    path = (root / str(value).replace("\\", "/")).resolve()
    if root not in path.parents:
        raise ValueError(f"Artifact path escapes the evaluation directory: {value}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        frame_id = value["frame_id"]
        if frame_id in records:
            raise ValueError(f"Duplicate frame_id={frame_id} in {path}")
        records[frame_id] = value
    return records


def _load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def _load_mask(path, shape):
    with Image.open(path) as image:
        mask = np.asarray(image).copy()
    if mask.dtype != np.uint8 or mask.shape != shape or not np.all((mask == 0) | (mask == 255)):
        raise ValueError(f"Expected unchanged uint8 0/255 mask of shape {shape}: {path}")
    return mask


def _overlay(image, mask):
    result = image.copy()
    selected = mask != 0
    result[selected] = np.rint(image[selected] * .55 + np.array([255, 40, 30]) * .45).astype(np.uint8)
    return result


def _difference(previous, current):
    """Exact prediction changes, not a correctness heatmap (RGB colors)."""
    old, new = previous != 0, current != 0
    result = np.zeros((*previous.shape, 3), np.uint8)
    result[old & new] = (180, 180, 180)
    result[new & ~old] = (40, 220, 40)
    result[old & ~new] = (220, 40, 220)
    return result


def _font(path, size):
    return ImageFont.truetype(str(path), size=size, index=0)


def _short_text(draw, text, font, width):
    if draw.textlength(text, font=font) <= width:
        return text
    while text and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def _render_page(items, path, title, *, font_path, overlay=False):
    margin, gap, heading, row_label, row_gap = 24, 18, 184, 68, 28
    column_width = max(340, max(item["image"].shape[1] * item["scale"] for item in items))
    width = margin * 2 + column_width * 4 + gap * 3
    height = heading + sum(row_label + item["image"].shape[0] * item["scale"] + row_gap for item in items) + 36
    canvas = Image.new("RGB", (width, height), (246, 248, 250))
    draw = ImageDraw.Draw(canvas)
    title_font, label_font, body_font = (_font(font_path, size) for size in (32, 24, 20))
    draw.text((margin, 20), title, font=title_font, fill=(20, 31, 45))
    draw.text((margin, 68), CONTEXT, font=body_font, fill=(65, 78, 92))
    legend = ("红色来自已保存的 mask；" if overlay else "白色为已保存的 mask；")
    legend += "差异：绿=新增，紫=移除，灰=共有（不代表正确/错误）；整数倍最近邻，无修边补洞。"
    draw.text((margin, 102), legend, font=body_font, fill=(65, 78, 92))
    for column, label in enumerate(("原始图像", "基线 · weak-line-v3", "可选弱线增强 · robust", "可选增强相对 v3 的差异")):
        draw.text((margin + column * (column_width + gap), 142), label, font=label_font, fill=(20, 31, 45))
    top = heading
    for item in items:
        image, previous, new, scale = item["image"], item["previous"], item["new"], item["scale"]
        image_height = image.shape[0] * scale
        draw.rectangle((margin - 8, top - 5, width - margin + 8, top + row_label + image_height + 10), fill="white")
        draw.text((margin, top), _short_text(draw, item["label"], label_font, width - 2 * margin), font=label_font, fill=(20, 31, 45))
        equality = "默认 = v3（逐像素相同）" if item["default_changed_pixels"] == 0 else f"默认与 v3 差异 {item['default_changed_pixels']} px"
        added, removed = np.count_nonzero((new != 0) & (previous == 0)), np.count_nonzero((new == 0) & (previous != 0))
        detail = (f"{item['coordinate_note']}；最近邻 ×{scale}；v3 {np.count_nonzero(previous)} / 可选增强 {np.count_nonzero(new)} px；+{added} / −{removed} px；{equality}")
        draw.text((margin, top + 34), _short_text(draw, detail, body_font, width - 2 * margin), font=body_font, fill=(65, 78, 92))
        panels = [image, *[_overlay(image, mask) if overlay else mask for mask in (previous, new)], _difference(previous, new)]
        for column, pixels in enumerate(panels):
            panel = Image.fromarray(pixels).convert("RGB")
            panel = panel.resize((panel.width * scale, panel.height * scale), Image.Resampling.NEAREST)
            left = margin + column * (column_width + gap) + (column_width - panel.width) // 2
            canvas.paste(panel, (left, top + row_label))
        top += row_label + image_height + row_gap
    draw.text((margin, height - 30), "像素数量是输出诊断，不是准确率。原始 PNG 与完整来源记录见 review/index.html。", font=body_font, fill=(65, 78, 92))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")


def _copy_original(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() == destination.resolve():
        raise ValueError("Review copy would replace its source")
    shutil.copyfile(source, destination)
    digest = _sha256(source.read_bytes())
    if _sha256(destination.read_bytes()) != digest:
        raise RuntimeError(f"Copied PNG changed: {destination}")
    return digest


def _add_main_link(path):
    if not path.is_file():
        return False
    marker = 'id="visibility-focus-review"'
    original = path.read_text(encoding="utf-8")
    if marker in original:
        return True
    link = ('\n<p id="visibility-focus-review"><a href="review/index.html">'
            '查看 7 张原图 / weak-line-v3 / 可选弱线增强 / 像素差异的高清审阅页、重点局部及原始 PNG</a></p>\n')
    if re.search(r"</h1\s*>", original, flags=re.IGNORECASE):
        updated = re.sub(r"(</h1\s*>)", lambda match: match.group(0) + link, original, count=1, flags=re.IGNORECASE)
    elif re.search(r"</html\s*>", original, flags=re.IGNORECASE):
        updated = re.sub(r"</html\s*>", lambda match: link + match.group(0), original, count=1, flags=re.IGNORECASE)
    else:
        updated = original + link
    path.write_text(updated, encoding="utf-8")
    return True


def _html_page(review, pages, focuses, audit):
    def anchor(path, label):
        return f'<a href="{html.escape(path, quote=True)}">{html.escape(label)}</a>'

    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>可见白线高清审阅</title>',
             '<style>body{font:16px "Microsoft YaHei",sans-serif;margin:24px;color:#17212b;line-height:1.6}img{max-width:100%;height:auto;image-rendering:pixelated}section{margin:28px 0}table{border-collapse:collapse;width:100%}td,th{padding:9px;border:1px solid #ccd4dc;text-align:left}small{color:#52606d}</style>',
             '<h1>7 张原图：weak-line-v3 / 可选弱线增强 / 像素差异高清审阅</h1>',
             '<p>' + html.escape(CONTEXT) + '</p>',
             '<p>只读取已保存的预测。黑白 mask 未做任何修饰；叠加图用同一 mask 着红。局部坐标为原始图像的 <code>x0,y0,x1,y1</code>，右、下边界不包含。所有图像放大均为最近邻。</p>',
             '<p>图中第三列是可选 new_robust（robust_weak 背景模式）；默认 new_soft 保留 v3 空间分割，仅改进连续帧时序。差异图：绿色是可选增强新增像素，紫色是移除像素，灰色是与 v3 共有像素。没有人工像素 GT，新增不等于正确，移除不等于错误。默认 new_soft、默认仅空间 new_soft_spatial、stage12 与 soft-v2 全部保留原始 PNG。</p>',
             '<p>' + anchor('../index.html', '返回主评估报告') + ' · ' + anchor('review.json', '审阅来源、坐标与 SHA256') + '</p>']
    equality = all(item["default_vs_weak_v3_changed_pixels"] == 0 for item in audit["images"])
    parts.append('<p><strong>' + ('已逐像素验证：7 张静态冷启动的默认 new_soft 与 weak-line-v3 完全相同。'
                                  if equality else '注意：部分静态默认 new_soft 与 weak-line-v3 不同；差异数量已写入来源记录。') + '</strong></p>')
    for page in pages:
        parts.append(f'<section><h2>{html.escape(page["title"])}</h2><p>'
                     + anchor(page["raw"], '黑白 mask 原图') + ' · ' + anchor(page["overlay"], '红色叠加原图') + '</p>'
                     + f'<img src="{html.escape(page["raw"], quote=True)}" loading="lazy"><img src="{html.escape(page["overlay"], quote=True)}" loading="lazy"></section>')
    parts.append('<h2>重点原坐标局部</h2>')
    for focus in focuses:
        parts.append(f'<section><h3>{html.escape(focus["title"])}</h3><p>{html.escape(str(focus["bbox_xyxy_exclusive"]))}；'
                     + anchor(focus["raw"], '黑白原图') + ' · ' + anchor(focus["overlay"], '红色叠加原图') + '</p>'
                     + f'<img src="{html.escape(focus["raw"], quote=True)}" loading="lazy"><img src="{html.escape(focus["overlay"], quote=True)}" loading="lazy"></section>')
    parts.append('<h2>原始 PNG：逐字节复制</h2><table><tr><th>样例</th><th>原图</th><th>stage12</th><th>soft-v2</th><th>weak-line-v3</th><th>默认 soft</th><th>默认 spatial</th><th>可选 robust</th></tr>')
    for item in audit["images"]:
        parts.append('<tr><td>' + html.escape(item["source_name"]) + '</td>' + ''.join(
            '<td>' + anchor(item["copies"][name], label) + '</td>'
            for name, label in (("image", "原图"), ("frozen_stage12", "stage12 mask"), ("frozen_soft_v2", "soft-v2 mask"), ("frozen_weak_v3", "weak-line-v3 mask"), ("new_soft", "默认 mask"), ("new_soft_spatial", "默认 spatial mask"), ("new_robust", "可选 robust mask"))) + '</tr>')
    parts.append('</table></html>')
    (review / "index.html").write_text("\n".join(parts), encoding="utf-8")


def render_review(input_path, *, scale=2, focus_scale=4, font_path=Path("C:/Windows/Fonts/msyh.ttc")):
    if isinstance(scale, bool) or not isinstance(scale, int) or not 1 <= scale <= 4:
        raise ValueError("scale must be an integer from 1 to 4")
    if isinstance(focus_scale, bool) or not isinstance(focus_scale, int) or not 1 <= focus_scale <= 8:
        raise ValueError("focus_scale must be an integer from 1 to 8")
    root = Path(input_path).resolve()
    review = (root / "review").resolve()
    if root not in review.parents:
        raise ValueError("review directory must remain inside the evaluation directory")
    font_path = Path(font_path).resolve()
    if not font_path.is_file():
        raise FileNotFoundError(f"Microsoft YaHei font was not found: {font_path}")
    report_path = root / "report.json"
    report = _read_json(report_path)
    dataset_ref = report["datasets"]["static"]
    manifest_path = _source_path(root, dataset_ref.get("manifest", "inputs/static/manifest.json"))
    manifest = _read_json(manifest_path)
    if manifest.get("has_gt") or not manifest.get("cold_start_each_frame"):
        raise ValueError("This review expects unlabeled independent static cold-start frames")
    frames = manifest["frames"]
    if len(frames) != 7:
        raise ValueError(f"Expected the seven original images, found {len(frames)}")
    method_refs = report["runs"]["static/auto"]["methods"]
    records = {method: _read_jsonl(_source_path(root, method_refs[method]["frames_jsonl"])) for method in METHODS}
    items, audit_images = [], []
    review.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        source_image = _source_path(root, frame["image"])
        image = _load_rgb(source_image)
        if frame.get("pixel_sha256") and _sha256(image[:, :, ::-1].tobytes()) != frame["pixel_sha256"]:
            raise ValueError(f"Cached original pixels do not match their manifest: {source_image}")
        source_name = Path(frame["source"]["path"]).name
        masks, paths, copies, hashes = {}, {}, {}, {}
        copies["image"] = f"raw/{index:02d}.original.png"
        hashes["image"] = _copy_original(source_image, review / copies["image"])
        for method in METHODS:
            record = records[method][frame["frame_id"]]
            source_mask = _source_path(root, record["paths"]["visible_mask"])
            masks[method] = _load_mask(source_mask, image.shape[:2])
            if record.get("output_visible_pixels") is not None and np.count_nonzero(masks[method]) != record["output_visible_pixels"]:
                raise ValueError(f"Mask pixel count disagrees with its saved record: {source_mask}")
            paths[method] = str(source_mask)
            copies[method] = f"raw/{index:02d}.{method}.visible.png"
            hashes[method] = _copy_original(source_mask, review / copies[method])
        changed = int(np.count_nonzero(masks["new_soft"] != masks["new_soft_spatial"]))
        default_changed = int(np.count_nonzero(masks["new_soft"] != masks["frozen_weak_v3"]))
        items.append({"label": f"{index + 1}. {source_name}", "source_name": source_name,
                      "image": image, "old": masks["frozen_stage12"], "new": masks["new_robust"],
                      "default": masks["new_soft"], "default_changed_pixels": default_changed,
                      "previous": masks["frozen_weak_v3"],
                      "spatial": masks["new_soft_spatial"], "spatial_changed_pixels": changed,
                      "scale": scale, "coordinate_note": f"原始尺寸 {image.shape[1]}×{image.shape[0]}"})
        audit_images.append({"frame_id": frame["frame_id"], "source_name": source_name,
                             "source_image": str(source_image), "source_masks": paths,
                             "copies": copies, "sha256_copied_bytes": hashes,
                             "default_vs_weak_v3_changed_pixels": default_changed,
                             "optional_robust_added_vs_weak_v3_pixels": int(np.count_nonzero((masks["new_robust"] != 0) & (masks["frozen_weak_v3"] == 0))),
                             "optional_robust_removed_vs_weak_v3_pixels": int(np.count_nonzero((masks["new_robust"] == 0) & (masks["frozen_weak_v3"] != 0))),
                             "soft_spatial_changed_pixels": changed})
    pages = []
    for page_index, group in enumerate((items[:4], items[4:]), 1):
        title = f"原图 / weak-line-v3 / 可选弱线增强 / 像素差异 · 第 {page_index} 页（{len(group)} 图）"
        paths = {"raw": f"full_raw_page{page_index}.png", "overlay": f"full_overlay_page{page_index}.png"}
        _render_page(group, review / paths["raw"], title, font_path=font_path)
        _render_page(group, review / paths["overlay"], title, font_path=font_path, overlay=True)
        pages.append({"title": title, **paths})
    focuses = []
    for prefix, bbox, title in FOCUS:
        matches = [item for item in items if item["source_name"].upper().startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Focus prefix {prefix!r} must match exactly one original image")
        original = matches[0]
        height, width = original["image"].shape[:2]
        x0, y0, x1, y1 = bbox if bbox is not None else (0, 0, width, height)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Focus crop {bbox} is outside the original {width}x{height} image")
        selected = {**original, "label": title + " · " + original["source_name"],
                    "scale": min(focus_scale, 3) if bbox is None else focus_scale,
                    "coordinate_note": f"原坐标 [{x0},{y0},{x1},{y1})"}
        for key in ("image", "old", "previous", "new", "spatial", "default"):
            selected[key] = original[key][y0:y1, x0:x1].copy()
        selected["spatial_changed_pixels"] = int(np.count_nonzero(selected["default"] != selected["spatial"]))
        selected["default_changed_pixels"] = int(np.count_nonzero(selected["default"] != selected["previous"]))
        paths = {"raw": f"focus/{prefix}_raw.png", "overlay": f"focus/{prefix}_overlay.png"}
        _render_page([selected], review / paths["raw"], title, font_path=font_path)
        _render_page([selected], review / paths["overlay"], title, font_path=font_path, overlay=True)
        focuses.append({"title": title, "source_name": original["source_name"],
                        "bbox_xyxy_exclusive": [x0, y0, x1, y1], "nearest_scale": selected["scale"], **paths})
    audit = {"scope": CONTEXT, "input_report": str(report_path), "input_report_sha256": _sha256(report_path.read_bytes()),
             "displayed_candidate_method": "new_robust", "default_method": "new_soft",
             "script_sha256": _sha256(Path(__file__).read_bytes()), "font": str(font_path),
             "mask_operations": "None. Original PNG bytes copied verbatim; figures only crop, tint overlays, and enlarge with nearest neighbor.",
             "images": audit_images, "pages": pages, "focuses": focuses}
    _html_page(review, pages, focuses, audit)
    audit["main_report_link_added"] = _add_main_link(root / "index.html")
    (review / "review.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Review: {review / 'index.html'}")
    print(f"Full pages: 4+3 images; focused crops: {len(focuses)}; default/v3 static identical: "
          f"{all(item['default_vs_weak_v3_changed_pixels'] == 0 for item in audit_images)}")
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(PROJECT_ROOT / "outputs/visibility_final"), help="Completed evaluation directory")
    parser.add_argument("--scale", type=int, default=2, help="Integer nearest-neighbor enlargement for full-image pages, 1..4")
    parser.add_argument("--focus-scale", type=int, default=4, help="Focus-crop enlargement, 1..8; the whole 5D image is capped at 3")
    parser.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc", help="Microsoft YaHei font file")
    args = parser.parse_args(argv)
    try:
        render_review(args.input, scale=args.scale, focus_scale=args.focus_scale, font_path=args.font)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
