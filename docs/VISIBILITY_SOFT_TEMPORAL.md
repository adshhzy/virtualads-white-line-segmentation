# 扩展搜索区、几何软约束与像素时序融合

> 本文保存 2026-10-24 的历史实现与结果（冻结版本 `baselines/soft_v2`）。2026-10-25 的当前默认实现、弱线恢复及新对照见 [WEAK_LINE_RECOVERY.md](WEAK_LINE_RECOVERY.md)。下文的旧参数、107 项测试和 `_v2` 报告属于当时版本。

本次改动针对旧 `visible_mask` 被窄 `geometry_band` 硬裁剪的问题。几何检测、局部中心/宽度观测、目标关联与运动估计保持原算法；改变的是最终像素分割。默认 `TemporalLineTracker()` 使用新实现。

## 可复现基线

`white_line/baselines/stage12/` 保存修改前全部 16 个 Python 源文件，`SNAPSHOT.json` 记录 SHA256，`config.json` 保存当时配置。该基线包括旧运动跟踪和“两侧采样均值 + 4.2、窄条带裁剪”的可见性计算，区别于更早的附件 ADV-LSD 原始基线。两者均保留。

```python
from white_line.baselines.stage12.tracker import TemporalLineTracker as FrozenTracker
from white_line.tracker import TemporalLineTracker

baseline = FrozenTracker()                         # 完整旧版本，正式比较入口
spatial = TemporalLineTracker(visibility_mode="soft_spatial")  # 新空间证据，无像素历史
temporal = TemporalLineTracker(visibility_mode="soft")       # 新空间证据 + 运动对齐融合
legacy_api = TemporalLineTracker(visibility_mode="legacy")   # 当前tracker中的旧像素路径
```

完整冻结版本的耗时是正式旧基线；当前 tracker 的 `legacy` 路径有新增返回字段的开销，不用它代替旧版耗时。

## 当前帧证据

`SoftVisibilityEstimator` 在拟合条带两侧各增加安全余量，默认每侧 `6 + 2 × uncertainty_px` 像素，上限 32。tracker 的不确定性代理由观测质量和运动残差组成并限制在 4 像素以内；它不是经标定的统计置信区间。搜索边界使用像素中心的解析距离，窄 `geometry_band` 只保留作诊断。

沿线默认建立 64 个背景剖面。每侧采样 4 个法向距离和 3 个相邻沿线位置，即每剖面最多 24 个灰度背景样本。背景位于扩展搜索区外，额外留 2 像素间隔。越界样本和遮挡插值足迹被排除，每侧至少需要 4 个有效样本。

- 分别计算两侧中位数与 `1.4826 × MAD`，再融合有效侧；只有一侧有效时增加门槛并降低评分。
- 基础对比度门槛为 `max(8, noise_gain × noise) + 0.1 × 两侧中位数差`，默认 `noise_gain=2.0`。
- 沿线插值背景与门槛，不跨越无有效背景的剖面。
- 在窄条带之外，按到窄条带边界的距离连续提高对比度要求、降低几何权重。强图像证据仍能通过，不会被窄条带直接截断。
- 评分为 `contrast / (contrast + threshold)` 再乘几何及背景可靠性权重。评分未校准为概率。

新像素进入仍需达到 0.58 的评分。已有可见像素允许较弱但仍为正的当前证据：`contrast > max(4.2, 0.6 × 强对比度门槛)`。低于这个弱门槛、背景未知、搜索区以外或显式遮挡的像素不可由历史变成可见白线。没有传入 `occlusion_mask` 时，不存在自动球员分割；白色衣服与交汇白线仍是干扰源。

## 时序融合

仅当当前几何观测通过验证、相机运动可靠、没有切镜/尺寸变化/时间间隔重置时使用上一帧像素历史。通过前帧到当前帧变换的逆矩阵，在历史置信度图中取样；ROI 的原点转换在整帧坐标中完成。

历史权重为 `exp(-dt_ms / 90) × motion_quality`。历史插值按有效支持归一化，避免把未知区域的零值插入白线边缘；部分支持还会降低历史权重。仅前帧已经可见的像素参与历史融合，其余像素直接采用当前评分，避免不可见的弱历史延迟新白线出现。二值输出进入门限为 0.58，历史可见像素退出门限为 0.42。

90 ms 是指数时间常数，不是最长保留时间。因此额外记录每个像素连续缺少强证据的时长，默认超过 `pixel_max_weak_ms=100` 时清零评分和可见性。暗缺口和显式遮挡立即清除；弱正对比区域最多保留这一有限时间。当前强证据恢复时年龄归零。这个时限限制局部假阳性残留，不能代替语义遮挡识别。

当前遮挡立即清除输出及历史。当前观测缺失时只允许原有的有期限几何预测，`visible_mask`/置信度清零、可见性为 unknown，并丢弃像素历史。运动无效时用当前空间证据，不执行未对齐融合。异常调用回滚内部状态，可以重试同一帧。

## 返回字段与性能

`TrackingResult` 新增：

| 字段 | 含义 |
|---|---|
| `visible_confidence` | 整帧 float32，范围 0–1；外观置信度分数，不是合成 alpha |
| `search_band` | 整帧 uint8 0/255 的扩展搜索区域 |
| `visibility_diagnostics` | 搜索余量、背景有效比例、门槛统计、历史权重和实际处理区域 |

`visible_mask` 仍为 uint8 0/255，允许超出 `geometry_band`，但不能超出 `search_band` 或用户 ROI。旧调用方若再执行 `visible[geometry_band == 0] = 0`，将重新引入被修复的问题。

空间计算仅枚举窄带像素；实际计算图像裁剪到包含整条线、搜索区和所有背景采样的包围框。历史置信度也只保留这个区域及其整帧原点。对外输出保持整帧尺寸，且不与内部历史共享可变内存。CPU OpenCV 单线程，无新增模型或 GPU 依赖。

## 对比入口

以下命令在子项目目录运行，输出目录必须不存在或为空：

```powershell
..\env\court_detector\Scripts\python.exe scripts/evaluation/run_visibility_compare.py --output outputs\visibility_final_v2 --frames 40
..\env\court_detector\Scripts\python.exe scripts/evaluation/run_visibility_compare.py --output outputs\visibility_1080p_final_v2 --suites synthetic --cases pan_zoom --frames 60 --width 1920 --height 1080 --fps 30
..\env\court_detector\Scripts\python.exe scripts/evaluation/run_visibility_stress.py --output outputs\visibility_stress_final --frames 60
..\env\court_detector\Scripts\python.exe scripts/visualization/render_visibility_focus.py --input outputs\visibility_final_v2
..\env\court_detector\Scripts\python.exe -m unittest discover -s tests -t . -v
```

原图和由原图生成的连续变换序列没有人工标签，不报告准确率。派生序列用已知仿射变换、曝光和轻噪声检查一致性，不能替代实拍直播。合成序列有独立生成器像素标签，所有方法仅首帧获得相同的几何初始化，主对比不接收真值运动、遮挡或切镜。可用 `--known-motion-diagnostic` 单独测试已知运动辅助。

正式时序指标同时报告有效比较帧对、空输出、召回和假阳性，避免把空 mask 算成稳定。合成抖动指标仅在共同可见真值域内计算；原图派生序列则在共同图像支持域内计算，二者不可直接混合。受控几何扰动实验额外测量整个前景并集的变化，并给出真值二值栅格本身的变化水平。

耗时只测 `tracker.process`，包含像素分割和历史维护，排除读取、保存、绘图和编码。各方法独立重放，保留首帧，P95/P99不代表直播端到端时延。静态图每图一次冷启动的耗时仅供描述。

## 2026-10-24 最终结果

最终输出是 `visibility_final_v2`、`visibility_1080p_final_v2` 和 `visibility_stress_final`；没有 `_v2` 的同名对比目录保留了中间候选结果。所有最终旧新几何参数与 `geometry_band` 逐帧一致，证明对比差异来自像素阶段。107 项测试通过，日志为 `outputs/visibility_tests_final.txt`；12 个视频完整解码和 HTML 链接检查通过，记录为 `outputs/visibility_artifact_checks.json`。

### 7 张实图

[完整三列与局部放大](../outputs/visibility_final_v2/review/index.html)；[全部数据、连续帧和指标](../outputs/visibility_final_v2/index.html)。每张图独立冷启动，无初始线、无外部遮挡输入；原图没有人工像素真值，下表只记录像素量，不是准确率。

| 样例前缀 | 旧 visible 像素 | 新 visible 像素 | 观察 |
|---|---:|---:|---|
| 18075025 | 1792 | 1618 | 局部更碎；球员没有实际遮住目标线，不能当遮挡验证 |
| 2222222 | 0 | 0 | 原有几何观测质量仍不足，SEARCH/unknown；没有解决模糊冷启动 |
| 5D0AE877 | 755 | 495 | 弱细线出现漏断，交汇处存在干扰 |
| 7AD8ACED | 5321 | 4734 | 深浅不均/疑似破损处不再整带填充，也有弱线漏检风险 |
| 8AA7717B | 1658 | 1974 | 已允许窄带外像素，交汇附近仍有扩张/毛刺 |
| A5F334C2 | 2527 | 1949 | 弱对比局部出现断裂 |
| A950DEF4 | 2786 | 2534 | 可见边缘较窄，仍有局部缺口 |

静态图的 soft 与 soft_spatial 二值结果逐像素相同；同一张独立图没有可用历史。

### 受控几何抖动隔离

60 帧、512×384、30 fps；所有方法接收完全相同的有扰动几何：中心 ±1.6 px、角度 ±0.22°、宽度 ±2.3 px。输入由独立生成器产生，融合使用已知运动。这里的耗时只包括像素阶段，不含检测和运动估计。

| 指标 | 冻结旧像素路径 | 新空间 | 新空间+时序 |
|---|---:|---:|---:|
| 平均 mask IoU | 0.8758 | 0.9937 | 0.9838 |
| 运动对齐 XOR/前景并集 | 22.83% | 5.16% | 4.89% |
| 平均召回 | 90.78% | 99.73% | 99.73% |
| 平均精确率 | 96.62% | 99.64% | 98.64% |
| 像素阶段 P95 | 0.86 ms | 1.94 ms | 2.70 ms |

真值二值栅格自身的对齐变化率为 4.55%，不是零。新时序相对旧版的变化率降低约 78.6%，但相对新空间方法增加了一些假阳性。该实验说明几何误差对 mask 的传递减弱，不能当作实拍稳定性结论。[原始报告](../outputs/visibility_stress_final/report.json)、[视频](../outputs/visibility_stress_final/comparison.mp4)。

### 原图派生连续帧

每图 40 帧、30 fps，包含可控平移/旋转/缩放、曝光和轻噪声。不是实拍比赛。指标为共同图像支持域内的运动对齐 XOR/前景并集，越低表示这一测量下的变化越少；不能反映准确率。每组有效样例均为 40/40 帧非空、39/39 对可评分。

| 样例 | 旧版 | 新空间 | 新空间+时序 |
|---|---:|---:|---:|
| 18075025 | 5.27% | 9.42% | 5.74% |
| 5D0AE877 | 15.78% | 24.78% | 18.25% |
| 7AD8ACED | 6.04% | 13.20% | 7.11% |
| 8AA7717B | 11.41% | 11.93% | 8.36% |
| A5F334C2 | 6.94% | 15.58% | 8.42% |
| A950DEF4 | 4.78% | 8.04% | 4.45% |

模糊图 2222222 三种方法均为 0/40 输出，没有可评分帧对，不能称为“零抖动”。新时序比新空间的变化率下降约 26%–46%，但与旧版相比仅 2 组改善、4 组变差。解除几何硬裁剪已完成，跨场况视觉稳定性尚未解决；背景统计和弱像素证据仍会波动。

### 合成连续帧与 1080p 耗时

三类 256×192、各 40 帧的自动运动主对照中，micro IoU（旧/新空间/新时序）分别为：平移变焦 0.9298/0.9611/0.9411，破损遮挡 0.9056/0.9509/0.9367，消失切镜 0.9272/0.9901/0.9711。当前主对照不给任何方法语义遮挡真值，白色衣物仍可能产生假阳性。时序方法的假阳性多于新空间方法，报告保留了完整 FP/召回；没有把更平滑等同于更准确。

1080p 单目标、60 帧、30 fps，现有 i9-14900KF、CPU OpenCV 单线程：

| 方法 | 平均 | P95 | P99 | 超过 33.33 ms |
|---|---:|---:|---:|---:|
| 冻结旧 tracker | 25.47 ms | 27.40 ms | 28.18 ms | 0/60 |
| 新空间 | 29.71 ms | 32.00 ms | 32.77 ms | 0/60 |
| 新空间+时序 | 33.48 ms | 34.94 ms | 35.37 ms | 41/60 |

新时序的平均像素阶段为 12.59 ms，运动估计 13.59 ms，几何观测 5.86 ms；该序列没有触发重捕。**当前 CPU 实现未稳定满足 30 fps 的单帧预算**，60 帧也不足以作为最坏耗时或生产验收。NVIDIA GPU 尚未用于此实现。此处为完整 tracker 算法耗时，排除解码/显示/编码；不能据此宣称端到端直播性能。[1080p 原始报告](../outputs/visibility_1080p_final_v2/report.json)。

仓库未找到可用的真实足球连续视频，足球命名的示例 MP4 仅 2 字节；其余可用相关视频是篮球。未下载或替换用户素材。真实镜头运动、复杂遮挡、弱远线和多目标直播仍需实拍验证。
