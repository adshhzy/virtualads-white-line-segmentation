# 弱白线连续性改进（2026-10-25）

本页记录历史标签 `weak-line-v3` 的实现与结果。当前默认时序修复和可选弱线增强见 [CONTINUITY_V4.md](CONTINUITY_V4.md)；本页历史数据保留不变。

本轮针对上一版 `soft_v2` 在磨损、模糊白线上的漏断。保持检测、几何观测、关联和相机运动估计不变，改动像素接纳和运动对齐后的弱证据确认。没有新增学习模型或 GPU 算子。

## 对照版本

- `white_line/baselines/stage12/`：最早的窄几何条带 + 相对背景亮度门槛 4.2。
- `white_line/baselines/soft_v2/`：本轮修改前的完整版本，19 个 Python 文件和配置的 SHA256 保存在 `SNAPSHOT.json`。七张图的冻结输出与上次交付逐像素一致。
- 当前 `TemporalLineTracker()`：改进后的空间证据 + 时序融合与弱证据确认。
- `TemporalLineTracker(visibility_mode="soft_spatial")`：相同空间证据，无像素历史，用于时序消融。

```python
from white_line.baselines.soft_v2.tracker import TemporalLineTracker as PreviousTracker
from white_line.tracker import TemporalLineTracker

previous = PreviousTracker()
current = TemporalLineTracker()
spatial_only = TemporalLineTracker(visibility_mode="soft_spatial")
```

## 当前帧如何判定

扩展搜索区和按几何距离连续变化的门槛仍保留。64 个背景剖面继续使用两侧中位数和 MAD；背景未知或显式遮挡不能由历史覆盖。

1. 对噪声引起的基本门槛设置上限：`min(24, max(8, 2*noise) + 0.1*两侧背景差)`，再考虑单侧可靠性和几何距离。这限制草地纹理对基本门槛的抬升。24 不是所有像素最终门槛的绝对上限。
2. 每个候选像素沿线采样 ±2、±4、±6 px，检查正对比是否持续；法向两侧各取三个外围样本的中位数，检查当前像素是否同时比两侧亮。这是图像推导的局部线结构支持，并非精细边缘定位或语义识别。
3. 两侧有效、沿线两方向均有支持且至少 75% 有效样本满足正对比时，采用 `min(7, max(4.2, 0.45*T))` 的弱线门槛。只剩一侧背景时不走弱线接纳和结构积累路径。
4. 当前亮度达到 `2*T` 的强线段端点可以凭至少一半沿线样本支持保留，减少真实缺口边缘被额外削掉的问题。
5. 分数为 `c / (c + (0.42/0.58)*实际门槛)`，使实际门槛直接对应 0.58。消除了旧版额外的 1.38 倍隐含要求。没有足够线结构的像素分数最多为 0.40，不能自行进入二值 mask。

始终要求当前正亮度证据。真实暗洞和显式遮挡不执行形态学填充。未传入 `occlusion_mask` 时没有自动球员分割；白球衣、交汇白线和条状草地亮斑仍可能混淆。

`PixelEvidence.structural_support` 是新增可选的同尺寸 float32 数组，范围 0–1，默认 `None` 兼容旧的自定义证据来源。它不是语义概率。原 `weak_contrast_ratio` 继续作用于无结构证据的保留门槛；结构弱线由独立的 `structure_contrast_ratio` 控制。

## 弱证据如何跨帧确认

除原有已显示像素的指数融合和进出门槛外，为未显示的结构弱像素新增独立待确认状态：

- 当前仍 eligible、分数至少 0.42，结构支持至少 0.6。
- 使用运动对齐后的历史位置；运动质量至少 0.65、历史结构覆盖至少 0.75，单次间隔不超过 80 ms。
- 至少 3 次连续观察且跨度达到 60 ms 才确认。在 30 fps 下通常是第 3 帧约 66.7 ms，在 25 fps 下约 80 ms。
- 时长和次数饱和，不无限累加亮度。持续存在当前结构证据时允许续证；结构失效立即清空待确认状态。
- 已显示像素丢失结构支持后回到原有最多 100 ms 的弱证据滞回；当前分数为零、不合格、显式遮挡立即清除。测量未知、切镜和重置清空全部像素历史。

`fuse_confidence` 默认仍返回四项。直接调用者需要使用 `return_pending=True` 获取第 5 项 `PendingEvidence`，并在下一帧通过 `previous_pending` 传回，才能启用新增确认。tracker 已处理 ROI 原点转换、状态清除、数组所有权及失败回滚。

四十帧主套中新增确认仅产生 14 个像素接纳事件，其中纹理弱线场景 3 个。当前样例的主要恢复来自空间判定，不能把效果主要归因于待确认状态；普通历史融合对本轮空间结果的降抖贡献更明显。

## 减少结构检查开销

结构采样只在背景有效、当前对比度大于 4.2、未遮挡的候选上计算，跳过最终不可能输出的像素；三样本中值用精确 min/max/sum 代替排序。95 个独立调用场景的 confidence、eligible、structural_support、search 数组逐位一致；随后整套 1788 条逐帧记录、8046 份数组再次验证输出完全一致。局部微基准降低了开销，但不代表达到整帧实时预算。

严格门槛分位数仍统计全部背景有效位置；弱门槛和实际门槛的分位数只统计被计算的候选位置，`threshold_statistics_domain` 显式标记域，`structure_sampled_pixels` 记录数量。密集与稀疏实现之间这几项诊断可改变，输出数组不变。参照源码和验证脚本位于 `outputs/perf_reference/`。

另修复非默认背景样本间距过小时，内部灰度裁剪错误截掉结构采样的缺陷；默认配置的采样范围不变。新增单元测试同时检查弱线接纳与完整图/裁剪图一致性。

## 运行和评估边界

在子项目目录执行，输出必须是不存在或为空的新目录：

```powershell
..\env\court_detector\Scripts\python.exe -m unittest discover -s tests -t . -v
..\env\court_detector\Scripts\python.exe scripts/evaluation/run_visibility_compare.py --output outputs\visibility_weak_v3_release --suites static synthetic derived weak --frames 40 --save-confidence-arrays
..\env\court_detector\Scripts\python.exe scripts/evaluation/run_visibility_compare.py --output outputs\visibility_weak_1080p_v3_release --suites synthetic --cases pan_zoom --frames 60 --width 1920 --height 1080 --fps 30
..\env\court_detector\Scripts\python.exe scripts/evaluation/run_visibility_stress.py --output outputs\visibility_weak_stress_v3_release --frames 60
..\env\court_detector\Scripts\python.exe scripts/evaluation/run_weak_holdout.py --output outputs\weak_holdout_v3_release
```

评估比较最早 hard、上版 soft_v2、本轮空间和本轮时序四种方法；开始与结束核对源文件哈希，防止边改代码边生成不可复现的报告。原图、精确 mask、置信度、每帧数据及视频单独保存。绘图仅按同坐标裁剪和最近邻放大。

七张原图和由它们生成的仿射、曝光、噪声连续帧没有人工真值。无真值的沿线覆盖与最长空段只描述输出，真实缺损也可能形成空段，不能解释成召回率。已标注合成场景的沿线指标要求每截面恢复至少 50% 真白线像素，并在真实无漆或遮挡处重置空段。抖动指标和准确度必须同时看，不能把空输出或错误区域不动称作稳定。

本轮仍没有可用的真实足球直播连续视频。合成、原图派生、已知运动的几何扰动均须与实拍验证区分。耗时为单线程 CPU 的 tracker.process，排除解码、编码、显示和文件写入；独立像素压力测试仅计像素阶段。

## 实际分割结果

[七图四列和局部对照](../outputs/visibility_weak_v3_release/review/index.html)，[全部连续帧、每帧数据和视频](../outputs/visibility_weak_v3_release/index.html)。132 项测试通过，日志为 `outputs/visibility_weak_tests_final.txt`。以下结果同时保留早期 hard、上版 soft 和本轮，避免只与退步版本比较。

下面的图像对照没有人工标注，像素量仅用于定位变化：

| 原图前缀 | 最早 hard | 上版 soft_v2 | 本轮 | 审阅说明 |
|---|---:|---:|---:|---|
| 18075025 | 1792 | 1618 | 1849 | 线身局部连接恢复，仍有边缘毛刺 |
| 2222222 | 0 | 0 | 0 | 上游几何观测仍为 SEARCH/unknown，未解决模糊冷启动 |
| 5D0AE877 | 755 | 495 | 704 | 部分细线缺口恢复，交汇附近仍有额外像素 |
| 7AD8ACED | 5321 | 4734 | 5157 | 磨损段部分连接恢复，仍保留明显缺口 |
| 8AA7717B | 1658 | 1974 | 2603 | 边缘扩张明显，不能据此声称准确度提高 |
| A5F334C2 | 2527 | 1949 | 2303 | 弱段改善，仍有碎点和空段 |
| A950DEF4 | 2786 | 2534 | 3121 | 连续性增强、边缘变宽，需标注验证 |

7AD 同坐标局部 `(70,190,155,345)` 的像素量为 hard 1172、上版 635、本轮 835；只能说明恢复了部分输出，不能认定恢复的每个像素都是真白线。静态图中本轮空间和时序逐像素相同，因为没有历史。

40 帧原图派生序列的运动对齐 XOR/前景并集（越低变化越少）：

| 原图前缀 | 最早 hard | 上版 soft_v2 | 本轮空间 | 本轮时序 |
|---|---:|---:|---:|---:|
| 18075025 | 5.27% | 5.74% | 6.62% | 5.48% |
| 5D0AE877 | 15.78% | 18.25% | 25.30% | 18.91% |
| 7AD8ACED | 6.04% | 7.11% | 9.41% | 6.83% |
| 8AA7717B | 11.41% | 8.36% | 12.34% | 8.64% |
| A5F334C2 | 6.94% | 8.42% | 10.53% | 8.06% |
| A950DEF4 | 4.78% | 4.45% | 7.14% | 4.77% |

本轮时序相对本轮空间六组均减少变化；相对上版只有三组改善、三组变差。每组有效序列均 40 帧非空、39 帧对可评分；222 全空，不计为零抖动。该结果不足以声称全面提升实拍稳定性。

纹理弱线合成序列包含独立真值、真实缺损、运动遮挡和亮斑：

| 指标 | 最早 hard | 上版 soft_v2 | 本轮时序 |
|---|---:|---:|---:|
| micro IoU | 0.8085 | 0.5305 | 0.5908 |
| 像素召回 | 87.04% | 59.06% | 65.80% |
| 假阳性像素总数 | 2439 | 3611 | 3627 |
| 真白线纵向覆盖 | — | 58.46% | 66.40% |
| 平均最长漏段 | 4.38 px | 25.80 px | 21.40 px |

本轮修复了一部分上版弱线回退，但该序列仍不如最早 hard。强线合成三场景的上版→本轮 micro IoU 为：pan_zoom `0.9411→0.9345`、worn_occlusion `0.9367→0.9624`、absence_cut `0.9711→0.9632`。改善和回退均保留在报告中。

额外 40 个静态受控场景（`scripts/evaluation/run_weak_holdout.py`，两方向/两噪声等级/两固定随机种子，带几何偏差、真实洞、外部遮挡和亮斑）隔离空间像素判定。该固定诊断集在开发时已查看，不能当作未见测试集或真实数据准确率：

| 加入的线对比度 | 上版召回 | 本轮召回 | 上版 FP | 本轮 FP |
|---|---:|---:|---:|---:|
| 6 | 6.18% | 26.66% | 157 | 49 |
| 9 | 17.35% | 64.87% | 157 | 61 |
| 15 | 74.51% | 89.55% | 157 | 87 |
| 25 | 97.62% | 98.69% | 157 | 116 |

无白线组 FP 为 `294→43`；真实洞中的 FP 为 `9→1`，不是绝对无误检。已提供外部 mask 的遮挡像素均保持零输出。[数据](../outputs/weak_holdout_v3_release/report.json)。

## 耗时与几何抖动压力测试

同一套 1080p、60 帧、30 fps 合成平移变焦，CPU OpenCV 单线程，完整 tracker.process：

| 方法 | 平均 | P95 | P99 | 超过 33.33 ms |
|---|---:|---:|---:|---:|
| 最早 hard | 25.33 ms | 27.85 ms | 28.56 ms | 0/60 |
| 上版 soft_v2 | 34.30 ms | 36.79 ms | 37.90 ms | 49/60 |
| 本轮空间 | 47.08 ms | 49.62 ms | 49.92 ms | 59/60 |
| 本轮时序 | 51.03 ms | 53.76 ms | 56.15 ms | 59/60 |

本轮时序平均像素阶段为 29.45 ms。**当前实现没有达到 1080p 25/30 fps 预算**，额外结构采样和数组计算仍是新增瓶颈；这次局部性能优化没有抵消新判定的全部开销。没有调用 NVIDIA GPU，不能把本轮实验实现当作直播上线验收。[原始耗时报告](../outputs/visibility_weak_1080p_v3_release/report.json)。

512×384、60 帧受控几何抖动（所有方法同一扰动几何，已知运动融合，仅计像素阶段）：

| 方法 | 平均 IoU | 对齐 XOR/前景并集 | 像素阶段 P95 |
|---|---:|---:|---:|
| 最早 hard | 0.8758 | 22.83% | 0.85 ms |
| 上版 soft_v2 | 0.9838 | 4.89% | 2.70 ms |
| 本轮空间 | 0.9850 | 5.40% | 4.55 ms |
| 本轮时序 | 0.9765 | 5.09% | 4.75 ms |

本轮仍显著减弱 hard 几何误差的传递，但相对上版没有进一步改善该强线压力场景；额外 FP 使 IoU 下降。[压力报告](../outputs/visibility_weak_stress_v3_release/report.json)。

最终交付目录均使用 `_release`，三套报告对应当前源码和配置，源文件哈希一致。每套目录含 `artifact_checks.json`。13 段视频共 560 帧完整解码，页面链接检查通过；所有四方法几何和 geometry_band 逐帧一致。[性能优化等价记录](../outputs/visibility_weak_v3_final/optimization_exactness.json) 和 [最终版本等价记录](../outputs/visibility_weak_v3_release/release_exactness.json) 保存了完整核对。其他 candidate、preflight、`_v3`、`_v3_final` 目录为保留的开发和对照记录。
