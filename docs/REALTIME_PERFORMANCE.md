# 实时性能优化与验收边界

当前验收口径已明确为[白线模块独立耗时](SEGMENTATION_MODULE_BENCHMARK.md)：外部提供相机参数，计时止于白线输出。本文保留此前完整优化过程及广告合成/流水线实验；这些合成指标不作为白线模块本身的速度。

本机 RTX 4090 的短 1080p 三目标验证中，默认 LSD 配合实际运动估计、固定源素材和有界 CPU/GPU 流水线，持续吞吐约 37–38 fps；30 fps 节拍回放没有丢帧或持续输入积压。单帧延迟和输出间隔仍有波动，尚未包含完整生产直播组件和长时间运行验证。

本轮以 `b509909426054be97099b96fb5ac494d72a8fe1d` 为完整源码基线，保留为 `realtime-baseline-b509909`。默认仍是 `FullLineSegmenter(observer_mode="lsd", tracking_mode="ema")`；本轮不修改采样密度、LSD 参数、宽度预热门控或跟踪参数。已有 `visible_mask`、冻结历史版本和报告保留。

## 改动

- 三个父线、三个业务子段各投影一次，分别使用该场次各线的冻结宽度。原实现为取每条线自己的宽度，将三个区域重复投影三遍。相机前后、地平线、离屏和有限子段检查保留。
- LSD 按调用复用已验证的线方向、法向和长度；同一图像上的多个探针合并调用 `cv2.remap`，插值方式、采样坐标和有效性判断不变。分块数量、沿整条父线收集证据及加权 SVD 不变。
- 剖面观察器用有效样本排序/分区计算中位数，减少 `nanmedian` 的 masked-array 包装成本。保留全部原剖面、阈值及 NumPy 标量运算规则。
- 整数/布尔遮挡图省略恒真的有限值扫描；浮点遮挡图仍拒绝 NaN/Inf。每次调用仍生成独立的灰度、遮挡快照。
- 新增广告输入适配器：旧全屏预投影素材可复用一个有大小上限的 RGBA 工作区；业务式固定素材则只在素材变动时更新版本，每帧读取新相机、投影、视频和局部保护 alpha。

这次是保持输出的性能修改，不是新增视觉恢复算法。若同帧几何和 `protection_alpha` 完全相同，在相同合成器与广告输入下，白线侵入、草地槽和帧间变化也相同；缺漆处保留原草地的问题仍然存在。

## 同输入 CPU 比较

使用独立包名加载不可变基线，四个 segmenter 分别维护历史状态；每帧轮换执行顺序。同一观察器比较优化前后，不将 LSD 切换到 profile 的算法差异记为性能优化。

全图场景共用一份冻结 v1 宽度档案，逐路深拷贝并持续检查。这是隔离直播性能的实验设计，不是对当前预热门控或真实米制漆宽的重新验证。七张原图只有已裁剪的 ROI，不提供被裁掉的整条父线信息。

计时覆盖 CPU `process` 内的投影、运动处理、观察、时序跟踪和局部 alpha。1080p 合成序列提供已知运动 H，因此这部分不包含 LK/RANSAC 图像运动估计；真实 720p 片段使用实际图像运动估计。输入生成/解码、宽度预热、评分、SHA 校验、文件写入及 GPU 合成不在这个计时内。报告同时保留全部直播帧与初始/切镜数帧后的统计，不删除慢帧。

逐帧比较目标 ID、状态、bbox、位置、方向、两端宽度及全部输出数组，并额外记录严格字节一致性。每次方法调用之后核对输入 SHA，防止共享数组被修改后影响后续方法。

本机同轮结果：687 个输入，240 帧预热、447 帧直播。LSD 和 profile 分别对 573 帧实际输出做比较（含 126 帧 ROI 派生序列的时序预热），两路均全部逐字节相同，alpha 最大差为 0；114 帧全图宽度预热不作为直播输出比较。七张原图的参考广告合成也逐像素相同。没有通过修改保护宽度或位置换取速度，序列中的抖动与优化前相同。

以下是全部直播帧的 CPU 平均 / P95，单位 ms；三组 1080p 均为三个目标同时入画。ROI 与 720p 数据另列，不能用于声称 1080p 性能。运行时为 Python 3.12、NumPy 2.5.2、OpenCV 5.0.0，基准显式使用一个 OpenCV 线程；库本身没有修改全局线程设置。

| 输入 | LSD 基线 | LSD 优化 | profile 基线 | profile 优化 |
|---|---:|---:|---:|---:|
| 七张原始 ROI | 7.64 / 10.38 | 7.29 / 9.77 | 5.25 / 6.83 | 3.96 / 5.73 |
| 七图派生运动 | 7.05 / 10.25 | 6.65 / 9.91 | 4.85 / 7.14 | 3.51 / 5.10 |
| TS 真实片段，720p | 16.48 / 18.67 | 14.68 / 17.42 | 14.45 / 16.10 | 12.08 / 13.89 |
| 公开留出，720p | 19.58 / 22.54 | 17.14 / 19.73 | 15.07 / 16.40 | 12.53 / 13.96 |
| 1080p 父线补充证据 | 26.60 / 27.56 | 22.47 / 23.08 | 21.52 / 22.43 | 15.24 / 16.17 |
| 1080p 投影抖动 | 26.63 / 28.30 | 22.29 / 23.17 | 21.43 / 22.39 | 15.23 / 15.84 |
| 1080p 缩放、切镜和遮挡 | 27.15 / 28.25 | 22.97 / 24.09 | 21.07 / 22.20 | 14.91 / 15.76 |

默认 LSD 在 1080p 三组降低约 15–16%，profile 降低约 29%。完整基线在本轮也比历史测量快，因此不使用历史 58–62 ms 与本轮数值直接计算加速倍数；表中全部来自同一进程的同轮比较。

证据：[精简汇总](../outputs/realtime_release/compact_summary.json)、[总报告与源哈希](../outputs/realtime_release/report.json)、[同输入核验](../outputs/realtime_release/same_input_check.json)、[产物审计](../outputs/realtime_release/artifact_checks.json)、[七图合成及差值](../outputs/realtime_release/seven_static/index.html)、[基线快照清单](../outputs/realtime_baseline_b509909/snapshot_manifest.json)。逐帧数值日志保留以下入口（不包含公开广播媒体）：

| 场景 | 汇总 | 逐帧记录 |
|---|---|---|
| 七原图 | [报告](../outputs/realtime_release/seven_static/report.json) | [JSONL](../outputs/realtime_release/seven_static/frames.jsonl) |
| 七图派生 | [报告](../outputs/realtime_release/seven_derived/report.json) | [JSONL](../outputs/realtime_release/seven_derived/frames.jsonl) |
| TS | [报告](../outputs/realtime_release/ts_worldcup/report.json) | [JSONL](../outputs/realtime_release/ts_worldcup/frames.jsonl) |
| 公开留出 | [报告](../outputs/realtime_release/public_holdout/report.json) | [JSONL](../outputs/realtime_release/public_holdout/frames.jsonl) |
| 父线补充 | [报告](../outputs/realtime_release/synthetic_parent_rescue/report.json) | [JSONL](../outputs/realtime_release/synthetic_parent_rescue/frames.jsonl) |
| 投影抖动 | [报告](../outputs/realtime_release/synthetic_projection_jitter/report.json) | [JSONL](../outputs/realtime_release/synthetic_projection_jitter/frames.jsonl) |
| 缩放切镜 | [报告](../outputs/realtime_release/synthetic_zoom_cut_occlusion/report.json) | [JSONL](../outputs/realtime_release/synthetic_zoom_cut_occlusion/frames.jsonl) |

复现（在源码 checkout 的根目录）：

```text
python scripts/benchmarks/benchmark_realtime.py --create-snapshot
python scripts/benchmarks/benchmark_realtime.py --output outputs/realtime_reproduced --preview-seven
```

默认快照来自上述 Git 提交。首次使用 `--create-snapshot` 导出，已有快照时去掉该选项后逐文件校验；不会覆盖现有快照或报告。真实 TS/公开留出帧须先按 [公开留出说明](PUBLIC_HOLDOUT_V1.md) 和 [标定数据说明](CALIBRATED_ROI_PIPELINE.md) 准备本地缓存。只运行本仓库已有样本可加 `--suites seven derived synthetic`。

## 广告接入的两种不同工作负载

`PreparedFrameAdvertisement` 接收已经投影到整幅图的 `ad_bgr/ad_alpha`，完整重写私有 float32 RGBA 工作区。素材内容每帧变化，版本也必须推进；重复 `frame_id` 不能阻止更新。该路径可以与旧 `_data_and_ad` 逐像素比较，但完整素材上传仍有成本。

`StaticProjectedAdvertisement` 自持有固定源素材；直播每帧更新相机、有限广告 bbox 和 ROI 局部坐标下的 `m_inv`，不在 CPU 上重建全屏广告。`project_ad_parameters` 生成裁剪后 bbox 对应的局部逆映射。新素材用 `replace_materials(..., content_version=新版本)` 显式替换；它不适用于未经通知的动画素材原地修改。

两者都调用现有同步 `virtualads.ImageRenderer.render_img`，返回独立 NumPy 视频帧。保护值为 1 表示保留当前原图；人物遮挡与白线保护取最大值；已羽化 alpha 使用 `mask_radius=0`。生产相机与模糊回调由业务方提供，本轮没有替换父 GPU 库的算法。

固定素材的接入方式如下。`segmenter` 已加载该场次的冻结线宽；`renderer` 通过 `make_protection_renderer` 初始化一次；素材通道顺序遵守现有 renderer 约定。`material_to_world` 来自广告在球场上的实际放置位置，不是单位矩阵占位：

```python
from white_line.render_inputs import StaticProjectedAdvertisement, project_ad_parameters

ads = StaticProjectedAdvertisement({("pitch", 1): source_artwork}, content_version=1)

# 每个直播帧：frame、H、K、w2c、前景遮挡均为当前值。
lines = segmenter.process(frame, frame_id, timestamp_ms, world_to_image=H,
                          occlusion_mask=foreground_mask)
placement = project_ad_parameters(frame.shape, H, material_to_world,
    source_artwork.shape[:2], placement_id="pitch", ad_id=1)
render_data = dict(K=K, w2c=w2c, dist_coeffs=dist_coeffs, frame_id=frame_id,
                  ad_params_1=[] if placement is None else [placement])
output = ads.render(renderer, render_data, frame, lines.regions,
                    foreground_items=current_foreground_items)
```

`output` 可跨后续帧和 renderer 关闭后保留。相机/遮挡/投影数组允许原地更新；每次调用都重新读取。无需每帧把广告源像素复制或预投影成 1080p RGBA。

固定源素材和旧全屏预投影 fixture 是不同工作负载，计时应分表解释，不能把换输入形式导致的差异全归为白线检测加速。GPU 测试链路不包含真实直播采集、解码、编码、网络或前置相机估计；是否达到整套直播 25/30 fps 仍需连同这些组件验收。

## 实际运动估计与串行 GPU 合成

RTX 4090 上用两个 1080p 连续场景，每场景 18 帧宽度预热、30 帧直播；每种方法/工作负载最初 6 次 renderer 调用单列，后 24 帧计分。八个候选逐帧轮换、串行测量，共 480 份完整 NumPy 输出，384 份计分。移除合成器提供的运动 H，由 segmenter 实际执行背景 LK/RANSAC，逐帧记录实际运动来源。

同一全屏预投影广告 fixture 的完整串行耗时如下，均为平均 / P95 ms。包含 CPU 白线处理、局部 alpha 打包、IPC、广告输入准备、实际 GPU 合成和同步独立 NumPy 输出：

| 场景 / 观察器 | 完整 b509909 基线 + 旧输入 | 优化核心 + 复用输入工作区 |
|---|---:|---:|
| 投影抖动 / LSD | 82.33 / 87.60 | 67.76 / 75.19 |
| 缩放切镜遮挡 / LSD | 82.72 / 88.24 | 66.80 / 72.48 |
| 投影抖动 / profile | 77.44 / 82.42 | 58.23 / 63.81 |
| 缩放切镜遮挡 / profile | 78.04 / 81.68 | 60.81 / 68.95 |

两条完整优化前后路径每帧的 alpha 与最终图像全部相同。另测“优化核心 + 旧输入”隔离素材准备收益，完整逐帧数值在报告中。全屏素材准备平均从约 18.5 ms 降至 7.2–7.5 ms，但此 fixture 仍未达到实时预算。

独立的固定源素材工作负载使用三个 128×256 四通道素材，共 1.5 MiB；每帧计算广告投影。它的串行耗时如下，不能直接与上表计算同任务加速比：

| 场景 | LSD / EMA 平均 / P95 | profile / EMA 平均 / P95 |
|---|---:|---:|
| 投影抖动 | 41.22 / 45.37 ms | 32.72 / 38.04 ms |
| 缩放、切镜和遮挡 | 41.69 / 46.14 ms | 34.18 / 38.65 ms |

profile 两组分别有 25%、37.5% 的计分帧超出 30 fps 的 33.33 ms 预算；这 48 帧均未超出 25 fps 的 40 ms 预算。默认 LSD 串行仍不足，不能将 CPU 核心达标描述为完整链路已达标。

素材投影还修复了单应矩阵尺度问题：GPU 的既有分母为 `z + 1e-8`，必须将局部逆矩阵在 ROI 中心的分母规范为 +1。正负 `1e12`/`1e-12` 等价 H 在真实 GPU 完整输出中已核验；不会改变父库的采样约定。11 项 GPU 契约检查还包括重复帧号下的原地相机/图像/遮挡更新、素材替换及输出跨后帧/close 后保留。

报告：[串行 GPU 汇总](../outputs/realtime_release/gpu_e2e_estimated_summary.json)、[完整记录](../outputs/realtime_release/gpu_e2e_estimated_final.json)、[源与正确性审计](../outputs/realtime_release/gpu_e2e_estimated_checks.json)。逐帧 prepared 对照共 240 组，最终图像及局部 alpha/bbox SHA 均一致；每候选有界保留最后两帧检查后续调用和关闭后的输出所有权，没有保存全部 480 帧到关闭。早期未归一化的中止实验保留在本地，不作为上述结论。

```text
python scripts/integration/check_realtime_renderer.py --output outputs/realtime_gpu_reproduced.json --live-frames 30 --motion-mode estimated
```

脚本优先使用 `PASTE_GPU_PYTHON`，CPU 解释器可用 `--cpu-python` 指定；不安装或修改任何环境。生产 camera/blur 回调尚未提供，测量使用明确标注的恒等畸变/模糊 fixture；前景源准备、输入生成、解码、编码及网络不计入。前景和广告投影/保护像素在每帧更新，未加载预计算分割结果。

## 有界 CPU/GPU 流水线

新增 `white_line.ordered_pipeline.OrderedPipeline`。唯一 prepare 线程顺序执行 CPU 分割，调用线程顺序执行同步 GPU 合成；GPU 处理本帧时 CPU 可以处理下一帧。固定两个在途许可、最多一个 READY 包；不跳帧、不合并帧。prepare 必须在提交前拥有 frame、相机/投影参数、局部 alpha 和前景数据，不能向 render 发布会被下一帧覆写的共享存储视图。

停止或异常会停止接收、唤醒并等待 prepare、清空待处理包。超时未退出的实例标记为不可复用，不能继续开新流；共享存储仍被读取时不会提前 unmap。默认只保留最近 256 条时序记录，长时间直播不会因诊断列表无限增长。

真实验证脚本 `scripts/integration/check_realtime_pipeline.py` 使用一个独立 CPU worker 与实际 GPU renderer。每个场景只预生成一次去除真值大数组的有限输入回放；每种模式重新初始化跟踪和渲染状态，重新计算全部分割结果。每组 60 帧，前 6 帧真实处理作为渲染预热，54 帧计分；两场景 × 两观察器 × 三模式共 720 次完整渲染，648 次计分。

下表是这次流水线实验自己的同轮结果。serial 和无节拍流水线是实测连续输出吞吐，不用两个阶段的均值反推，也不与上一节包含多工作负载轮换的数值相减：

| 场景 / 观察器 | serial 持续输出 | 无节拍流水线 | 30 fps 节拍输出 | 节拍模式单帧延迟 P95 |
|---|---:|---:|---:|---:|
| 投影抖动 / LSD | 32.44 fps | 37.78 fps | 29.918 fps | 34.31 ms |
| 缩放切镜遮挡 / LSD | 23.95 fps | 36.98 fps | 30.055 fps | 45.39 ms |
| 投影抖动 / profile | 34.47 fps | 51.43 fps | 29.905 fps | 34.34 ms |
| 缩放切镜遮挡 / profile | 29.78 fps | 52.48 fps | 29.887 fps | 37.07 ms |

30 fps 的到达时刻固定为 `start + index / 30`，不会因处理阻塞而重置。四组均零丢帧、最多两帧在途、最多一帧 READY；输入接收延迟 P95 均不超过 0.61 ms，未观察到持续输入积压。输出间隔 P95 仍为 34.29–37.02 ms，不能称为每帧严格在 33.33 ms 内交付。首尾四分位平均延迟变化分别为 LSD +3.36/−1.67 ms、profile +6.03/+7.75 ms；保留波动，不将短序列称为数小时稳定性验收。

720 份完整输出的 SHA、局部 alpha、输入和完整冻结宽度档案均与对应 serial oracle 相同。验证 sink 在计时内只保存引用，完整 SHA 和所有权检查在计时后执行；没有用预计算 mask 或少检测帧换取吞吐。实际 prepare/render 时间区间重叠有逐帧记录。

记录：[流水线精简汇总](../outputs/realtime_pipeline_release/compact_summary.json)、[完整报告](../outputs/realtime_pipeline_release/report.json)、[正确性与源审计](../outputs/realtime_pipeline_release/artifact_checks.json)、[投影抖动逐帧](../outputs/realtime_pipeline_release/projection_jitter.json)、[缩放切镜逐帧](../outputs/realtime_pipeline_release/zoom_cut_occlusion.json)。本轮另通过 [405 项全回归](../outputs/realtime_unit_all.txt) 及其后新增/更新的 11 项流水线专项测试，包含实际 Windows 子进程树中止和共享存储仍在读取时的清理保护。

内存范围：每个场景的有限预解码输入缓存为 497,679,840 B，CPU worker 共享工作区为 33,177,600 B；验证 sink 暂存 60 个完整输出、最多 373,248,000 B，每模式结束释放。这些是测试输入/验收缓存，不是产品流水线队列；产品只保留两个自持有包，每包本轮最大约 6.98 MB，此外有一个 worker 工作区和 renderer 的既有缓存。

复现时使用已有 GPU 解释器，不修改环境：

```powershell
$gpuPython = if ($env:PASTE_GPU_PYTHON) { $env:PASTE_GPU_PYTHON } else { "../env/paste_gpu_performance/Scripts/python.exe" }
& $gpuPython scripts/integration/check_realtime_pipeline.py --output outputs/realtime_pipeline_reproduced --live-frames 60
```

CPU 解释器用 `--cpu-python` 指定；默认是相邻 `env/court_detector`。生产接入可将现有按序分割和同步合成包装为两个 callback：

```python
from white_line.ordered_pipeline import OrderedPipeline

# prepare_owned_packet：按序分割并返回独立拥有的图像、相机参数、alpha 等。
# render_owned_packet：同步调用 ads.render(...)，返回独立 NumPy 帧。
pipeline = OrderedPipeline(prepare_owned_packet, render_owned_packet,
                           on_abort=interrupt_owned_cpu_worker)
pipeline.run(frame_source, on_output=consume_output)
```

实时帧源本身已带节拍时不再设置 `fps`；测试回放才显式用 `fps=30`。输出 callback 必须同步消费或进入业务方另行有界的队列。摄像机采集/编解码、现场标定、实际广告模糊回调及长时间运行仍不在本次回放验收范围内。
