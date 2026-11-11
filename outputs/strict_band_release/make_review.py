"""Build a text-only landing page from existing evidence; never render images/video."""
from html import escape
import hashlib
import json
from pathlib import Path

RELEASE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value,message):
    if not value:
        raise ValueError(message)


def link(path,label):
    return '<a href="'+escape(path.as_posix(),quote=True)+'">'+escape(label)+'</a>'


def number(value,digits=3):
    return '\u2014' if value is None else f'{value:.{digits}f}'


def pct(value):
    return '\u2014' if value is None else f'{100*value:.3f}%'


def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(x)+'</th>' for x in headers)+\
        '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+
        '</tr>' for row in rows)+'</tbody></table></div>'


def figure(path,label):
    require((RELEASE/path).is_file(),'Missing existing review image: '+str(path))
    return '<figure><a href="'+escape(path.as_posix(),quote=True)+'"><img loading="lazy" src="'+\
        escape(path.as_posix(),quote=True)+'" alt="'+escape(label,quote=True)+'"></a><figcaption>'+\
        escape(label)+'</figcaption></figure>'


def main():
    # Formal timing must have ended and passed its separate offline audit first.
    quality_path=RELEASE/'quality_summary_v2.json'
    quality=read(quality_path)
    audit_path=RELEASE/'runtime_audit.json'
    audit=read(audit_path)
    require(audit['status']=='verified','Unverified runtime evidence')
    require(audit['source_checkpoint']==quality['checkpoint_commit'],'Quality/runtime checkpoint mismatch')
    report_path=RELEASE/'comparison_v2/report.json'
    require(sha(report_path)==quality['source_report_sha256'],'Quality report SHA mismatch')
    report=read(report_path)
    names=sorted(report['datasets'])
    photos=[n for n in names if n.startswith('seven_static_')]
    require(len(photos)==7,'Expected exactly seven original photo ROIs')
    out=RELEASE/'index.html'
    require(not out.exists(),'Refusing to overwrite existing landing page')
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>严格白线条带保护对比</title>
<style>body{font:15px/1.65 system-ui;margin:24px auto;padding:0 18px;max-width:1600px;background:#141b22;color:#e6edf4}a{color:#8ad2ff}h1,h2,h3{line-height:1.3}.scroll,.strip{overflow:auto}.strip{display:flex;gap:10px;margin:14px 0}figure{margin:0;flex:0 0 calc(20% - 8px);min-width:180px}img{display:block;width:100%;height:330px;object-fit:contain;background:#080d12}video{max-width:100%}figcaption{padding:7px 0}table{border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:8px 12px;border-bottom:1px solid #42515d}th:first-child,td:first-child{text-align:left}.note{padding:12px 16px;background:#23333c;border-left:3px solid #75bad4}code{overflow-wrap:anywhere}details{margin:14px 0}</style>
<h1>严格白线条带保护：原图、基线与当前版本</h1>
<p>当前默认：硬边有限几何条带，边距与外羽化均为 0；只在规定子段内保留原始画面。LSD 修正中心和方向，宽度仍由外部投影提供。独立逐帧修正采用 4px／两倍可见线宽上限，75% 上限以内不做几何收缩，之后连续限幅。没有颜色阈值参与最终 alpha。</p>
<p class="note">本次解决的是几何条带外的保护扩边。条带落在草地上，或真实缺漆时，仍会保留那里的原始草地。硬边会放大像素边界跳变；本次结果不能声称闪烁、侵漆和草地槽全部改善。实拍样本没有白漆像素真值；连续照片样本是生成运动，合成场景使用已知标定，不等于真实直播视频。</p>''']
    html.append('<p>'+link(Path('comparison_v2/index.html'),'完整四方法画廊及已有连续视频')+' · '+
        link(Path('quality_summary_v2.json'),'效果审计 JSON')+' · '+link(Path('runtime_audit.json'),'专用耗时审计 JSON')+
        ' · '+link(Path('comparison_v2/report.json'),'原始效果报告')+' · '+
        link(Path('audit_runtime.py'),'本机耗时审计脚本')+'</p>')
    html.append('<h2>七张原始困难 ROI</h2><p>每行依次为原图、基线广告合成、当前广告合成、基线 alpha、当前 alpha。点击图片查看原尺寸。广告为相同参考叠加，人物保护保持独立 max 并集，不代表生产广告版位。</p>')
    for name in photos:
        folder=Path('comparison_v2')/name
        frame=folder/'frames/00000'
        label=name.removeprefix('seven_static_original_roi_')
        html.append('<h3>'+escape(label)+'</h3><div class="strip">'+''.join(figure(frame/file,title)
            for file,title in (('original.png','原图'),('baseline_composite.png','基线合成'),
                ('current_composite.png','当前合成'),('baseline_alpha.png','基线 alpha'),
                ('current_alpha.png','当前 alpha')))+'</div>')
        html.append('<details><summary>查看同一位置局部放大</summary><div class="strip">'+
            ''.join(figure(frame/file,title) for file,title in (('focus_original.png','原图局部'),
                ('baseline_focus.png','基线局部'),('current_focus.png','当前局部'),
                ('baseline_focus_alpha.png','基线局部 alpha'),('current_focus_alpha.png','当前局部 alpha')))+
            '</div></details><p>'+link(folder/'index.html','该样本四方法完整对比')+' · '+
            link(folder/'frames.jsonl','该样本全部帧记录')+' · '+link(frame/'input.json','输入与来源')+'</p>')
    html.append('<h2>效果与稳定性：保留代价信息</h2>')
    rows=[]
    labels={'baseline':'旧 expanded 基线','current':'当前 hard strict',
            'strict_inside_aa':'内羽化 0.5px 消融','strict_unbounded':'无新增修正限幅消融'}
    for group,data in quality['groups'].items():
        for method,m in data['methods'].items():
            gt=m.get('synthetic_gt') or {}
            rows.append([escape(group),escape(labels.get(method,method)),m['frames'],
                number(m['outside_own_geometry_mass_sum']),
                pct(m['outside_input_prior_mass_fraction']),
                number(m['alpha_temporal']['weighted_l1_over_union'],5),
                number(m['geometry_temporal']['mean'],5),
                pct(gt.get('paint_intrusion_ratio')),pct(gt.get('missing_paint_protected_fraction'))])
    html.append(table(['样本组','方法','帧数','自身几何外 alpha 总量','输入条带外占比（代理）',
        '对齐 alpha L1/并集','几何变化均值 px','合成侵漆比例','合成缺漆段保护比例'],rows))
    html.append('<p>“自身几何外为零”只描述最终几何的栅格支撑；LSD 可相对输入投影修正几何，因此输入条带外占比仍可能非零。照片上的该占比是代理指标。合成侵漆比例越低表示参考广告进入白漆越少；缺漆段保护比例越高也意味着越多缺漆草地被原样保留。alpha 相对变化的分母随条带面积变化，不能单独作为视觉质量结论。</p>')
    html.append('<h2>连续帧预览</h2><p>每段五个面板依次为原图／基线／当前硬条带／0.5px 内羽化／无新增修正限幅。原始 PNG 与完整帧 JSON 为权威证据，视频只是压缩预览。优先使用已发布的宽高比修正 H.264；未发布时只提供原始视频链接，其 360×240 面板存在缩放变形，请返回 PNG 核对。</p>')
    for name in names:
        if report['datasets'][name]['frames']<=1:
            continue
        published=Path('published/videos')/(name+'.mp4')
        raw=Path('comparison_v2')/name/'comparison.mp4'
        if (RELEASE/published).is_file():
            html.append('<details><summary>'+escape(name)+'（已发布宽高比预览）</summary><video controls loop muted playsinline preload="none" src="'+
                escape(published.as_posix(),quote=True)+'"></video><p>'+link(published,'打开 H.264 预览')+'</p></details>')
        elif (RELEASE/raw).is_file():
            html.append('<p>'+link(raw,name+' 原始压缩预览（面板缩放变形）')+'</p>')
    html.append('<h2>1080p 单／双线专用耗时</h2><p>四同步调用线程、四帧处理通道，每通道三个观察进程；记录单帧串行调用与并发调用的完整墙钟，包括模块内复制、IPC 和资源等待。使用外部已知标定，包含模块投影／ROI；相机估计、输入生成、解码、宽度预热、启动、广告合成、评分和 I/O 不在计时内。主测与预先固定的反向复测分开呈现，不合并、不丢弃慢帧。</p>')
    rows=[]
    for round_name,round_data in audit['rounds'].items():
        for name,data in round_data['datasets'].items():
            for method,modes in data['measurements'].items():
                for mode,t in modes.items():
                    s=t['call_wall_ms']
                    rows.append([escape(round_name),'单线' if '_one_' in name else '双线',
                        escape(labels[method]),'串行' if mode=='serial' else '四调用并发',s['count'],
                        number(s['mean']),number(s['p95']),number(s['p99']),number(s['max']),
                        t['at_least_10ms'],t['max_slow_run']])
    html.append(table(['轮次','视野','版本','调用','帧数','均值 ms','P95 ms','P99 ms','最大 ms',
        '≥10ms 帧数','最长慢帧串'],rows))
    html.append('<p>所有计时帧和慢帧均保留；本次专用场景为 zoom_cut_occlusion，帧日志包含其输入、切镜、遮挡元数据。观察任务子计时是并行任务区间之和，与整帧墙钟嵌套，不能直接相加。此测量不能保证所有机器或真实直播条件下的硬 10ms 上限。</p>')
    html.append('<h2>全部逐帧记录与证据</h2><ul>')
    for name in names:
        folder=Path('comparison_v2')/name
        html.append('<li>'+link(folder/'index.html',name)+' · '+link(folder/'frames.jsonl','全部效果帧 JSONL')+'</li>')
    for round_name,r in audit['rounds'].items():
        for method,report_record in r['reports'].items():
            relative=Path(report_record['path']).relative_to('outputs/strict_band_release')
            html.append('<li>'+link(relative,f'{round_name}/{method} 计时报告')+'</li>')
        for name,data in r['datasets'].items():
            for method,record in data['frame_records'].items():
                relative=Path(record['path']).relative_to('outputs/strict_band_release')
                html.append('<li>'+link(relative,f'{round_name}/{method}/{name} 全部计时帧 JSONL')+' · '+
                    link(relative.parent/'report.json','样本计时报告')+'</li>')
    for path,label in (('PLAN.md','预定对照计划'),('runtime/execution.json','实际耗时命令与退出状态'),
            ('run_runtime.py','串行运行命令生成器'),('baseline/snapshot_manifest.json','旧版源码快照校验清单'),
            ('baseline/native_files.json','保留的旧原生库哈希'),('published/video_conversion.json','视频呈现转换记录'),
            ('published/video_qa.json','全部预览解码帧数及像素宽高比核对'),
            ('transcode_review.py','视频转换脚本'),('quality_iterations_comparison.json','两次迭代对照摘要'),
            ('python_tests_v2.txt','普通入口 645 测试'),('native_tests_v2.txt','原生入口 645 测试')):
        html.append('<li>'+link(Path(path),label)+'</li>')
    html.append('</ul><p>效果与计时源码检查点：<code>'+escape(quality['checkpoint_commit'])+
        '</code>；基线：<code>'+escape(audit['baseline_checkpoint'])+'</code>。</p><p>效果摘要 SHA256：<code>'+
        sha(quality_path)+'</code><br>耗时审计 SHA256：<code>'+sha(audit_path)+'</code></p><p>'+link(Path('comparison/report.json'),
        '保留的第一轮效果报告（35d0c8b；图库保留在本地）')+' · '+link(Path('quality_summary_v1.json'),'第一轮效果摘要')+
        ' · '+link(Path('make_review.py'),'本页纯文本生成器')+'</p></html>')
    out.write_text('\n'.join(html)+'\n',encoding='utf8')
    print(out)


if __name__=='__main__':
    main()
