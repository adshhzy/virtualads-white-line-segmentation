"""Render exact saved composite crops; never modify a prediction or input."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FOCUS = [('7AD', 3, (70, 190, 155, 345)),
         ('222', 1, (50, 130, 135, 310)),
         ('A5F', 5, (25, 150, 100, 310))]
METHODS = ('visible_baseline', 'raw_projection', 'stable_protection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    root = args.dataset.resolve()
    report_path = root / 'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    output = root / 'focus'
    if output.exists():
        raise FileExistsError('Use a dataset without a focus directory')
    font = ImageFont.truetype(str(args.font), 22)
    small = ImageFont.truetype(str(args.font), 18)
    output.mkdir()
    records = []
    for name, index, bbox in FOCUS:
        row = report['frames'][index]
        if name not in row['scene_id']:
            raise ValueError('Expected original seven-image ordering')
        input_path = root / row['artifacts']['input']
        arrays_path = root / row['artifacts']['arrays']
        original = np.asarray(Image.open(input_path).convert('RGB'))
        with np.load(arrays_path, allow_pickle=False) as data:
            arrays = [original] + [data['composite__' + method][..., ::-1].copy() for method in METHODS]
        x0, y0, x1, y1 = bbox
        scale, gap, header = 4, 16, 116
        tile_w, tile_h = (x1 - x0) * scale, (y1 - y0) * scale
        canvas = Image.new('RGB', (4 * tile_w + 5 * gap, tile_h + header + 40), '#eef2f5')
        draw = ImageDraw.Draw(canvas)
        draw.text((gap, 10), name + '：困难区域实际广告合成', font=font, fill='#142635')
        draw.text((gap, 43), f'原坐标 {bbox}；最近邻 4×；同一局部先验、广告与前景；无像素 GT', font=small, fill='#314354')
        labels = ['原图', '可见像素基线', '原始投影条带', '稳定保护条带']
        for column, (label, array) in enumerate(zip(labels, arrays)):
            left = gap + column * (tile_w + gap)
            draw.text((left, 80), label, font=font, fill='#142635')
            patch = Image.fromarray(array[y0:y1, x0:x1]).resize((tile_w, tile_h), Image.Resampling.NEAREST)
            canvas.paste(patch, (left, header))
        draw.text((gap, header + tile_h + 9), '保护带保留原始颜色；缺漆处的草地槽也是真实输出，没有补白或修饰。', font=small, fill='#314354')
        filename = name + '.png'
        canvas.save(output / filename)
        records.append(dict(sample=name, frame_index=index, bbox=list(bbox), scale=scale,
            output=filename, input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
            arrays_sha256=hashlib.sha256(arrays_path.read_bytes()).hexdigest()))
    manifest = dict(report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
        renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        operations='Exact crop and nearest-neighbor display only; no mask/colour cleanup.', records=records)
    (output / 'sources.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8', newline='\n')
    figures = ''.join(f'<h2>{html.escape(row["sample"])}</h2><img src="{row["output"]}">' for row in records)
    page = '<!doctype html><meta charset="utf-8"><title>困难区域保护合成</title><style>body{font:18px system-ui;margin:25px}img{max-width:100%}</style><h1>破损、弱漆与模糊区域</h1><p>四列依次为原图、可见像素基线、原始投影条带、稳定保护条带。七图只具有诊断先验，没有像素 GT。</p><a href="../review/index.html">全部七图</a> · <a href="sources.json">来源与坐标</a>' + figures
    (output / 'index.html').write_text(page, encoding='utf-8', newline='\n')
    print(output / 'index.html')


if __name__ == '__main__':
    main()
