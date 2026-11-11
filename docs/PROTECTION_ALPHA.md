# 投影条带保护与广告合成

`ProtectedWhiteLineSegmenter` 增加连续的 `protection_alpha`，用于广告合成时保留当前原视频。白漆缺失、弱白漆、泥土以及遮挡物的原始颜色都会保留，不会被绘成白色。代价是保护带内无漆的草地也挡住广告；这一成本需要与白线被广告侵入一起检查。

原 `CalibratedWhiteLineSegmenter`、像素证据和时序融合代码没有改写。完整标定入口的 `visible_mask`、置信度与几何条带逐数组对照冻结版；新业务保护不使用可见 mask 来挖洞。修改前七个必要模块按原始字节冻结到 `white_line/baselines/calibrated_v1/`，`SNAPSHOT.json` 记录 SHA256 和来源提交 `35970a4ae21eb4aa04a47d95e0a874b050265400`。更早的 `weak-line-v3` 和其他基线继续保留。

## 两个输出的含义

| 输出 | 数据格式 | 用途 |
|---|---|---|
| `visible_mask` | ROI `uint8`，0/255 | 当前图像支持的可见白漆像素，仍可能碎裂或误分 |
| `protection_alpha` | ROI `float32`，0..1 | 保留原视频的连续有限条带；1 表示完全保护 |
| `raw_protection_alpha` | ROI `float32`，0..1 | 同一投影先验直接画带的对照，不做图像修正或时序稳定 |
| `protection_geometry` | 整帧坐标 `LineGeometry` | 稳定后的保护位置与宽度 |
| `raw_protection_geometry` | 整帧坐标 `LineGeometry` | 输入投影先验的位置与宽度 |

保护状态在 `region.diagnostics['protection']['status']` 中。区域的原有 `status` 继续描述可见像素路径；因此 `no_current_evidence` 可以同时具有完整保护条带。不能把保护 alpha 当成白漆概率、白漆真值或替换 `visible_mask` 的分割准确率证据。

## 稳定和边缘处理

保护条带以每帧投影端点和物理宽度为起点。只有支持足够、残差较小的法向剖面观测才修正位置与宽度；弱观测不会逐像素关闭条带。位置和宽度分别采用时间常数 100 / 250 ms 的更新，弱观测时位置更新更慢，宽度沿运动预测保持并受当前投影上限约束。

保护历史优先使用独立背景运动。默认每帧仅保留最长边 480 px 的缩略图，三个目标共享一次 LK 背景运动；供给独立 `motion_h` 时使用该变换。标定入口在独立估计失败后可退回相邻标定 H 的运动，诊断明确记录 fallback。由同一有噪标定计算的运动不能独立消除标定抖动，退回路径不作这一保证。resize 的像素中心偏移计入运动坐标转换。

稳定后的端点相对当前投影最多修正 16 px（由 `max_offset_px` 配置），宽度受当前先验和 64 px 上限约束，避免历史漂移或白衣片段无限扩大条带。切镜、场景变化、尺寸变化、输入模式变化、超过 250 ms 的间断清理历史；缺乏可用运动时不沿用未对齐历史。新保护的默认 `min_calibration_quality=.5`，低于它不输出保护；调用方应把 `calibration_untrusted` 当成需要检查标定或暂停该广告位的状态，而不是“已确认没有白线”。该质量值是上游分数，非概率。

默认核心在漆宽外增加 `.75 px` 余量，只在核心外再用 `1 px` 平滑过渡；端点核心余量为 `1 px`。核心权重保持 1，不对整条细带做高斯模糊。有限端点继续有效，背景搜索 ROI 绝不整体作为保护区域。为防止保护边缘被观察 ROI 硬裁，构造时验证 padding 足够容纳最大修正、宽度增长和过渡，默认 `(50,70)` 通过；不允许以 `padding=(0,0)` 静默截掉保护边缘。

球员遮挡会排除其作为白线几何观测的证据，但不会从保护带中扣洞。合成时，独立球员/前景保护与线带取最大值并集。线带只能保留落在其内部的球员像素，整个人仍需前景分割输入；本轮没有新训练球员分割模型。

## 接入现有广告渲染器

父项目 `virtualads.ImageRenderer` 已消费 `mask_coor_list`，其最终公式为 `original * protection + rendered_ad * (1-protection)`。新适配器使用这一真实公共入口，不复制 GPU 渲染内核，不改写父仓库。广告投影、畸变和运动模糊的生产回调继续由原业务 owner 提供；这不会自动矫正保护 mask 的坐标。

当前 K/w2c 入口按针孔投影计算，不消费 `dist_coeffs`。图像、标定与保护 alpha 必须在同一坐标系：畸变明显时，在一致去畸变图像上处理/合成，或先把保护 alpha 映回原视频坐标再交给渲染器。渲染器直接按原图像素消费 mask，不能只给广告应用畸变却让 mask 留在针孔坐标。模板与投影约定见[已有标定入口说明](CALIBRATED_ROI_PIPELINE.md)。

```python
from white_line.protection import ProtectedWhiteLineSegmenter
from white_line.protection_compositing import (
    make_protection_renderer, render_with_protection,
)

segmenter = ProtectedWhiteLineSegmenter()
# owner / render_options / imgs_raw 来自现有广告业务。
renderer = make_protection_renderer(owner, render_options, device="cuda:0")
last_shot = None
try:
    for frame, frame_id, pts_ms, shot_id, data_dict in stream:
        cut = shot_id != last_shot
        if cut:
            renderer.reset_history()
        result = segmenter.process(
            frame, frame_id, pts_ms, K=data_dict['K'], w2c=data_dict['w2c'],
            scene_id=shot_id, force_cut=cut,
            # occlusion_mask=full_frame_foreground,
        )
        output = render_with_protection(
            renderer, dict(data_dict, frame_id=frame_id), frame, imgs_raw, result.regions,
            # foreground_items=[{'bbox': ..., 'mask': normalized_foreground_alpha}],
        )
        last_shot = shot_id
finally:
    renderer.close()
```

切镜或 seek 必须由上游通知：同时清理 segmenter 的时序状态与 renderer 的相机/模糊历史；同一 shot_id 内 seek 时也应传 `force_cut=True` 并调用 `renderer.reset_history()`。本入口不宣称自动识别所有切镜。

`make_protection_renderer` 固定 `mask_radius=0`，已生成的 alpha 不再接受第二次羽化。传入的前景保护也应已完成其需要的边缘处理；旧二值前景若依赖合成端高斯羽化，应先单独生成前景 alpha，再取并集。现有 `data_dict['mask_coor_list']` 被保留、复制并附加线带，不原地修改调用方字典；每帧从当前业务字典构建，不递归累计上帧返回的 mask 列表。

该适配器的区域 alpha、已有 mask 列表和 `foreground_items` 均要求 CPU NumPy 数组；不会隐式接受 CUDA Tensor。渲染字典的 `frame_id` 应与本帧分割一致，避免缓存沿用旧帧。

`render_with_protection` 验证 bbox 与 ROI 数组匹配、权重有限且在 0..1，拒绝把 0/255 可见 mask 隐式当 alpha。按目标传递 ROI，GPU 消费端完成整帧并集；需要独立整帧数组时才调用 `result.compose_protection_alpha()`。CPU `composite_ad` 是已投影广告的对照合成器，不替代 GPU 的素材投影、畸变或生产模糊回调。

## 困难样本和对照边界

七张原图缺全图、原 bbox 与相机参数，本次在 `data/protection_demo/seven_roi_priors.json` 保存固定的局部端点和视觉宽度估计。六张中心线参考旧 v3 结果并经视觉核对；模糊图 `2222222` 用明确记录的视觉估计。这些是诊断输入，不能算检测成功或独立人工 GT，也不能证明原相机标定准确。端点覆盖原裁图，实际世界业务端点未知。

七图局部入口为 `process_projected(..., priors=...)`。它使用冻结版的几何修正、空间像素证据及像素时序组件产生可见基线，同一帧三种保护策略使用同一份输入先验、广告和前景。新条带的收益不再与无先验的冷启动检测混为一谈。照片派生序列有已知 warp、遮挡、先验扰动和切换，但不是实拍连续视频。

真实连续帧继续使用 TS-WorldCup 的两个各 40 帧片段，原生 1280×720，标定是公开近似 H，25 fps 仅为回放时间假设，没有白线像素 GT。实际运动估计用于保护；数据 H 用于事后对齐诊断，标定误差会影响该指标。公共源图及派生广告预览保留在本地缓存，不复制进 Git。

四类原生 1080p 合成场景同时含三个目标，覆盖清晰线、弱漆/真实缺漆/浅色泥土、标定先验偏移与抖动、缩放/切换/已知球员遮挡。可见漆线、前景、预期线段范围、缺漆和浅色土壤标签独立于被测算法生成；不把完整几何带当成“正确保护”的真值。

## 指标

合成真值分别统计真实可见白漆上的有效广告侵入、缺漆处被阻挡的广告，以及预期条带之外额外保护的面积。保护原始缺漆会增加草地槽，这是策略代价，会保留在报告中。七图和真实视频没有像素 GT，只报告保护面积、输出缺失、运动对齐变化与局部视觉，不输出伪造的准确率。

时序指标包含对齐后的 alpha 变化、最终合成画面变化、原视频变化参照，以及位置/宽度变化；缺失输出单独计数。不同源画面、球员运动和重采样也会改变最终合成，数值不能只归因于算法抖动。

CPU 核心、整帧 alpha 并集、CPU 参考合成、真实 GPU 渲染分别计时。GPU 验收使用实际 `ImageRenderer` 并返回独立、可立即消费的 NumPy 帧，但测试 owner 的广告模糊回调是明确标记的合成 fixture。当前 GPU 环境没有 OpenCV，不能把另一个环境的 CPU 核心均值与 GPU 均值相加，冒称完整直播端到端实测。

## 复现入口

```text
python scripts/evaluation/run_protection_compare.py --suites seven derived real synthetic --frames 24 --output outputs/protection_reproduced
python scripts/audits/audit_protection_artifacts.py outputs/protection_reproduced/seven_static
python -m unittest discover -s tests -t . -v
```

真实数据未缓存时，先运行 `scripts/data/prepare_calibrated_samples.py`。GPU 合成验收使用安装了 sibling `virtualads` 的专用环境：

```text
python scripts/integration/check_protection_renderer.py --input-npz outputs/protection_reproduced/synthetic_missing_weak_pale/gpu_input.npz --output outputs/protection_gpu/check.json --repeats 30 --warmup 5
```

所有评估使用新的输出目录。完整原始数组用于审计，精选页面用于浏览；正式结果和限制在下面记录。

## 2026-10-26 正式对照

共 351 帧：7 张原图、7×24 张照片派生帧、两个各 40 帧的真实片段、四类各 24 帧的 1080p 合成。全部帧处理成功；所有方法的目标输出缺失计数为 0。零缺失仅表示接口产生输出，不能代表位置正确。三种方法共用相同原图、广告、投影先验和前景输入。

| 对照内容 | 浏览入口 |
|---|---|
| 七张原图的实际广告合成 | [全部七图](../outputs/protection_release/seven_static/review/index.html)、[破损、模糊与弱漆局部](../outputs/protection_release/seven_static/focus/index.html) |
| 七图的运动、遮挡、先验抖动派生序列 | [视频与精选帧](../outputs/protection_release/seven_derived/review/index.html) |
| 准确投影、清晰白线 | [合成对照](../outputs/protection_release/synthetic_clean/review/index.html) |
| 真实缺漆、弱漆与浅色土壤 | [合成对照](../outputs/protection_release/synthetic_missing_weak_pale/review/index.html) |
| 标定先验偏移和抖动 | [合成对照](../outputs/protection_release/synthetic_prior_bias_jitter/review/index.html) |
| 缩放、切换与遮挡，含最坏帧 | [合成对照](../outputs/protection_release/synthetic_zoom_cut_occlusion/review/index.html) |
| 真实连续帧，仅统计纳入仓库 | [逐帧报告](../outputs/protection_release/ts_worldcup/report.json)、[耗时](../outputs/protection_release/ts_worldcup/timings.csv) |

本地完整浏览入口为 `outputs/protection_release/index.html`；它包含广播缓存引用，未纳入仓库。精选 HTML 克隆后可离线打开，原始 NPZ、未精选帧和广播媒体需按复现命令重建。

### 广告侵入与草地槽

下表为合成 GT 上的白漆广告侵入率：真实可见白漆上仍生效的广告 alpha 总量，除以该处本可生效的广告 alpha 总量。数值越低越好，不能与 IoU 混用。

| 场景 | 可见像素基线 | 原始投影带 | 稳定保护带 |
|---|---:|---:|---:|
| 清晰线 | 0.267% | 0.047% | 0.038% |
| 缺漆、弱漆与浅色土壤 | 2.873% | 0.049% | 0.083% |
| 先验偏移与抖动 | 2.352% | 13.773% | 1.581% |
| 缩放、切换与遮挡 | 4.798% | 13.444% | 3.610% |

稳定保护消除了按像素阈值挖洞，但没有消除几何错误。准确投影的缺漆场景，原始投影带的侵入率反而更低；不能声称每个场景都优于直接投影。缩放/切换场景的最坏帧为 frame 17，稳定保护仍有 10.49% 的白漆广告侵入，已保留在精选页面。该帧说明重置后的先验误差和观测修正仍需要生产标定配合。

| 场景 | 可见基线 / 原始投影 / 稳定保护：预期线段范围之外的等效保护像素/帧 |
|---|---:|
| 清晰线 | 42.5 / 447.5 / 481.9 |
| 缺漆、弱漆与浅色土壤 | 1657.5 / 388.6 / 529.8 |
| 先验偏移与抖动 | 1688.3 / 1042.3 / 746.1 |
| 缩放、切换与遮挡 | 1732.7 / 1053.2 / 731.1 |

这里的等效像素是测试广告覆盖域内、排除目标预期范围和已知前景后，被阻挡的广告 alpha 总和，不是真实草地的语义分割面积。清晰线上的保护余量明显增加带外保留；缺漆场景中，稳定保护使缺漆处的广告阻挡比例从可见基线的 65.98% 增至 100%，原始投影也是 100%。这些草地槽是当前“保留原画面”的确定代价，不能用增加像素阈值来同时消除而又保证连续保护。

七图的 7AD 破损处，稳定带连续保留原始弱线与草地，广告不再从阈值孔洞穿入；222 模糊图保留的是灰绿条带，不能称为恢复了白漆。两者的四列局部原样放大展示在上表入口，没有补白或人工清理预测。

### 连续帧变化

| 序列 | 对齐 alpha 变化：可见 / 原投影 / 稳定 | 最终合成变化：可见 / 原投影 / 稳定 |
|---|---:|---:|
| 七图派生，154 对有效帧 | 0.1183 / 0.2183 / 0.0416 | 0.00860 / 0.01145 / 0.00739 |
| 先验抖动，23 对有效帧 | 0.1558 / 0.3013 / 0.0653 | 0.01234 / 0.01671 / 0.01105 |
| 真实片段，78 对有效帧 | 0.2878 / 0.0967 / 0.1330 | 0.01399 / 0.00895 / 0.01177 |

七个派生场景各自的 alpha 与合成变化均低于两个对照；合计 alpha 变化比可见基线低 64.8%。该结果验证已知运动下的抗扰动能力，不能替代实拍长时直播。几何位置变化并非所有指标都更低，例如派生序列的法向端点变化为可见基线 0.0263 px、新保护 0.0367 px；像素孔洞减少才是主要收益。

真实 TS 片段上，新保护的对齐变化小于可见基线，却大于原始投影带。对齐运动由该数据同一套相邻标定 H 构成，与原投影同源，原投影法向位移接近零是构造结果；不能把此代理指标当成独立稳定性真值。保护算法自身优先使用图像运动估计，报告保留这些不同来源。真实片段没有白漆标签，尚不能证明真实草皮破损上的保护准确率。

TS 回放没有独立球员 mask，广告仍可能盖住保护带外的球员；合成数据的遮挡验证使用已知前景输入，不能代表已经解决了真实球员分割。

### 耗时与核验

CPU OpenCV 单线程；下表为同一次联合处理的边界计时：原可见路径、新保护额外处理和完整核心。直接端点模式与全图标定模式的边界详见报告，不能把它们解释为三套独立实现的速度竞赛。

| 输入 | 可见路径均值 ms | 保护额外均值 ms | 核心均值 / P95 ms |
|---|---:|---:|---:|
| 七张不同尺寸原 ROI | 11.58 | 2.43 | 14.12 / 19.39 |
| 七图派生序列 | 11.70 | 1.54 | 13.43 / 19.73 |
| 原生 720p 真实片段 | 8.39 | 7.96 | 16.77 / 19.15 |
| 1080p 三目标清晰线 | 24.24 | 5.54 | 30.18 / 32.36 |
| 1080p 三目标缺漆场景 | 26.47 | 5.53 | 32.39 / 35.39 |
| 1080p 三目标先验抖动 | 26.57 | 5.65 | 32.57 / 34.85 |
| 1080p 三目标缩放切换 | 26.82 | 5.76 | 32.94 / 35.81 |

完整核心包含额外的流程开销，因此不等于前两列简单相加。CPU 参考合成在 1080p 约 126–128 ms，只用于离线逐像素对照；真实广告业务走 GPU 适配器。1080p 困难场景核心 P95 已超过 30 fps 的 33.3 ms 单帧预算，尚未包含正式直播解码、生产投影/模糊、合成及输出，不能据此宣称稳定 30 fps。

完整分组和逐场景数值见[分析汇总](../outputs/protection_release/analysis_summary.json)。测量前的[239 项测试记录](../outputs/protection_release_tests.txt)、报告修正后的[240 项全套测试](../outputs/protection_final_tests.txt)与[351 帧产物审计](../outputs/protection_release/artifact_checks.json)保留；审计逐帧复算实际合成、alpha 契约、真值指标和运动对齐指标，并检查源哈希、帧数、精选链接和视频帧数。

RTX 4090 / PyTorch 2.9.1+cu128 的真实 `ImageRenderer` 验收使用同一份保存的 1080p 原图、广告与三种 alpha，每方法 5 次预热、30 次正式测量，单独串行运行：

| 合成策略 | 完整合成调用均值 / P95 ms |
|---|---:|
| 可见像素基线 | 13.164 / 13.654 |
| 原始投影带 | 13.198 / 13.723 |
| 稳定保护带 | 13.177 / 13.726 |

三者差异没有性能意义。计时包含接入函数、上传、GPU 合成和可直接消费的独立 NumPy 输出，排除白线核心、alpha 生成、解码和编码。本次上传保存的整帧 alpha，未以三个局部 ROI 上传；广告 owner 使用演示 identity blur，尚未验证生产运动模糊回调的预算。父渲染仓库提交为 `eed04b5fd2dcd6e8a86970af5a9e4129d96b5283`，未修改其实现。

1080p、7AD 和 222 的实际输入均通过 GPU 像素核验：alpha 并集精确、权重 1 完全保留原图、权重 0 与不保护广告结果相同；分数 alpha 相对已量化参考的最大差为 1/255。每份检查还包含不同尺寸和输入值的动态案例，释放 renderer 后 mask 工作区归零。

证据：[1080p GPU 报告](../outputs/protection_release/gpu_renderer/check.json)、[7AD 报告](../outputs/protection_release/gpu_renderer/seven_7ad.json)、[222 报告](../outputs/protection_release/gpu_renderer/seven_222.json)；[1080p 输入来源](../outputs/protection_release/gpu_renderer/main_input.provenance.json)、[7AD 输入来源](../outputs/protection_release/gpu_renderer/seven_7ad_input.provenance.json)、[222 输入来源](../outputs/protection_release/gpu_renderer/seven_222_input.provenance.json)。逐数组缓存未全部发布，可按记录重建。

测量完成后，修正了报告中将所有对齐运动称为“独立运动”的通用文案，并增加动态来源字段及对应回归测试；算法、保存画面和全部数值保持不变，未重跑测量。[执行报告、原完整审计、源快照与修正记录](../outputs/protection_release/execution_evidence.html)同时保留。当前 `artifact_checks.json` 明确标记本次修正只重审 metadata，并引用原始完整审计；完整缓存仍可用普通审计命令重新逐像素复算。
