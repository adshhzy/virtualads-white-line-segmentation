"""Publish seven/synthetic views and numeric evidence, never broadcast media."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.evaluation.evaluate_protection import composite_ad

STYLE = '<style>body{font:17px system-ui;max-width:1300px;margin:30px auto;padding:0 20px;background:#17191d;color:#eee;line-height:1.6}a{color:#8cf}img,video{max-width:100%}section{border-top:1px solid #777;padding:18px 0}</style>'


def panel(images, labels, scale):
    h, w = images[0].shape[:2]
    tile_w, tile_h = max(180, w * scale), h * scale
    canvas = Image.new('RGB', (tile_w * len(images), tile_h + 35), '#17191d')
    draw = ImageDraw.Draw(canvas)
    for index, (pixels, label) in enumerate(zip(images, labels)):
        image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        image = image.resize((w * scale, tile_h), Image.Resampling.NEAREST)
        canvas.paste(image, (index * tile_w + (tile_w - w * scale)//2, 35))
        draw.text((index * tile_w + 7, 8), label, fill='white')
    return canvas


def publish(root):
    root = Path(root).resolve()
    destination = root / 'published'
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'index.html').exists():
        raise FileExistsError('Refusing to overwrite an existing published report')
    dataset = root / 'seven_static'
    report = json.loads((dataset / 'report.json').read_text(encoding='utf-8'))
    crops = json.loads((ROOT / 'outputs/seven_sample_masks/report.json').read_text(encoding='utf-8'))['crops']
    sections, provenance = [], []
    for row in report['frames']:
        if row['failed']:
            raise ValueError('Cannot publish failed static comparison')
        artifacts = row['artifacts']
        original = cv2.imread(str(dataset / artifacts['input']))
        if original is None:
            raise ValueError('Missing static input')
        with np.load(dataset / artifacts['arrays'], allow_pickle=False) as arrays:
            methods = ('full_line_v1', 'profile_adaptive')
            composites = [composite_ad(original, arrays['ad_bgr'], arrays['ad_alpha'], arrays['alpha__'+method], arrays['foreground_alpha'])[0] for method in methods]
            alphas = [cv2.applyColorMap(np.rint(arrays['alpha__'+method]*255).astype(np.uint8), cv2.COLORMAP_VIRIDIS) for method in methods]
        name = row['scene_id'].removeprefix('original_roi_')
        main = f'seven_{row["index"]:02d}.png'
        panel([original, *composites], ['Original', 'full-line-lsd-v1.1', 'profile + adaptive'], 2).save(destination / main)
        alpha = f'alpha_{row["index"]:02d}.png'
        panel(alphas, ['v1.1 alpha', 'profile + adaptive alpha'], 2).save(destination / alpha)
        body = f'<section><h2>{html.escape(name)}</h2><img loading="lazy" src="{main}"><details><summary>对照 protection_alpha（相同色标）</summary><img loading="lazy" src="{alpha}"></details>'
        for crop in crops:
            if crop['image'] not in name:
                continue
            x0, y0, x1, y1 = crop['bbox_xyxy']
            x0, x1 = np.clip([x0, x1], 0, original.shape[1])
            y0, y1 = np.clip([y0, y1], 0, original.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            target = f'focus_{row["index"]:02d}.png'
            panel([item[y0:y1, x0:x1] for item in [original, *composites]],
                  ['Original (3x)', 'full-line-lsd-v1.1', 'profile + adaptive'], 3).save(destination / target)
            body += f'<p>{html.escape(crop["label"])}，固定历史裁剪框，不改变算法输出。</p><img loading="lazy" src="{target}">'
        sections.append(body + '</section>')
        provenance.append(dict(index=row['index'], input_sha256=row['decoded_bgr_sha256'],
            composite_sha256={m: row['methods'][m]['composite_sha256'] for m in methods}))
        for method, composite in zip(methods, composites):
            if hashlib.sha256(composite.tobytes()).hexdigest() != row['methods'][method]['composite_sha256']:
                raise ValueError('Published composite differs from formal result')
    (destination / 'seven.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>七张困难图：原图与实际合成</title>' + STYLE + '<h1>原图 / v1.1 / 剖面与自适应跟踪</h1><p>原尺寸输出以最近邻放大，保持实际像素。草地槽仍是原草地；没有白漆真值，不能据此宣称分割准确率。所有方法共用广告与先验。</p>' + ''.join(sections), encoding='utf-8', newline='\n')
    (destination / 'pixel_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8', newline='\n')
    names = {'seven_static': '七张静态困难图：完整五方法', 'seven_derived': '七图派生连续帧',
        'synthetic_parent_rescue': '1080p：破损与准确投影', 'synthetic_projection_jitter': '1080p：破损与投影抖动',
        'synthetic_zoom_cut_occlusion': '1080p：缩放、切镜与遮挡'}
    links = ''.join(f'<li><a href="../{name}/review/index.html">{label}</a> · <a href="../{name}/artifact_checks.json">审计</a></li>' for name, label in names.items())
    numeric = {}
    for path in sorted(root.glob('*/report.json')):
        item = json.loads(path.read_text(encoding='utf-8'))
        numeric[path.parent.name] = {key: item[key] for key in ('summary', 'runtime', 'primary_method', 'capture_definition', 'width_profiles')}
    (destination / 'summary.json').write_text(json.dumps(numeric, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    body = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>白线定位与跟踪迭代对照</title>' + STYLE + '<h1>白线定位与跟踪迭代对照</h1><p>固定宽度、相同输入：冻结保护版本、冻结全线 v1.1、剖面 EMA、剖面自适应、LSD 加剖面自适应。默认业务入口保持兼容，候选模式显式选择。</p><p><a href="seven.html">先看七图清晰对照与重点放大</a> · <a href="summary.json">六组数字汇总</a> · <a href="pixel_provenance.json">展示像素核验</a></p><ul>' + links + '</ul><p><a href="../ts_worldcup/report.json">TS 真实序列数字记录</a> · <a href="../ts_worldcup/artifact_checks.json">TS 数字与本地缓存审计</a>。真实广播图像及派生媒体不在发布入口链接；没有独立像素真值，模板宽度不是实测米制宽度。</p><p><a href="../e2e/check.json">逐帧 CPU → 三个局部 ROI → 真实 CUDA 合成</a>。包含当前帧 CPU 处理和同步 NumPy 输出；不含解码编码、网络及生产运动模糊回调。</p><p>稀疏检查点重新核对像素，对所有帧核对几何和汇总；不冒充全帧缓存审计。缺漆处的保护仍保留原草地，不能同时承诺槽内广告连续。</p>'
    (destination / 'index.html').write_text(body, encoding='utf-8', newline='\n')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(publish(parser.parse_args().root))
