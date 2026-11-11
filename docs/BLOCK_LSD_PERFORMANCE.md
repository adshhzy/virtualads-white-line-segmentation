# 分块 LSD 等价提速（2026-10-29）

本页保留 `block-lsd-v2` 阶段的结果。最新完整模块实时配置及同轮 19.80 → 8.33 ms、P95 20.99 → 9.34 ms 的结果见[10 ms 模块说明](TEN_MS_MODULE.md)。

本轮优化默认 `FullLineSegmenter(observer_mode="lsd", tracking_mode="ema")` 的重复辅助计算。单独测量白线模块，原图、相机投影、运动矩阵和遮挡输入由数据提供；不包含相机估计、广告合成、GPU、视频解码或文件写入。

改动前完整版本保留为 `block-lsd-baseline-428e33d`（428e33d43a30cd90f3166cd4f865b11d1995fb29），本轮发布为 `block-lsd-v2`。旧 `realtime-v1`、包内冻结基线和 `visible_mask` 接口继续保留。

## 实际改动

- 双边缘配对先检查几何上是否可能提供至少三个有效点；完全不可能的配对跳过像素探针。遮挡有效点不足时跳过后续灰度探针。
- 单边缘完全落在已有双边缘支持的采样格内，或完全不满足位置门限时提前退出。部分有效的候选保持原采样数组长度、顺序和坐标；缩短数组会改变 OpenCV SIMD/尾部插值的浮点舍入，因此没有采用。
- 横向坐标偏移每条父线计算一次；分别构造 x/y 映射，避免原先完整的双通道 float64 临时网格，保持乘加顺序和亚像素坐标字节一致。
- 全有效块无需为不存在的无效像素计算填充值中位数；已是 float32 的灰度块避免再复制。
- 新增逐块实际 `tile_shape`、`lsd_called`；测速报告区分块数、调用数、返回线段数、候选点数和处理像素数。

仍按 **160 px** 长度、**24 px** 常规重叠覆盖整条可见父线，末尾补块位置不变。没有扩大块长、减少检测覆盖、跳帧、降低采样密度或调整 SVD/时序门限。部分尾块仍有较大重叠；合并它们会改变局部归一化与权重，属于后续需要另行验证的算法变化。

## 同轮速度对比

纯 CPU，OpenCV 单线程；新旧实现以独立包导入、独立跟踪器状态运行，每帧轮换先后顺序。二者加载同一个历史实现预热得到的完整冻结宽度档案。每个场景首帧和切镜帧均计入。

三个原生 1920×1080 场景，每帧同时处理三个目标，每场景 18 帧预热加 60 帧直播，共 **180 个直播计时帧**：

| 指标，ms/帧 | 改动前 | 当前 |
|---|---:|---:|
| 完整白线模块平均 | 22.00 | **19.91** |
| 完整白线模块 P95 | 23.28 | **21.37** |
| 最慢帧 | 24.24 | 25.48 |
| 全父线观察阶段平均 | 14.56 | **12.43** |
| 其中坐标/像素采样计时平均 | 4.10 | **2.60** |
| 其中 LSD detect 调用平均 | 4.12 | 4.11 |
| 其中 SVD 调用平均 | 1.05 | 1.05 |

平均模块耗时下降 **9.49%**。180 帧均低于 30 fps 的 33.33 ms 单帧预算；最慢帧没有改善，因此不能宣称每个耗时分位都更快。这里的观察子计时不是完整互斥分解，还存在归一化、筛选、去重和不确定性计算。

这组输入平均每帧 **14.27 次 LSD 调用**，最大 15 次，优化前后完全一致；平均重采样 112,549.73 个条带像素。旧版未记录实际块尺寸，旧版像素统计留空。首个直播帧典型为中线 6 块、左右各 4 块。速度收益来自调用周边的计算，LSD 本身耗时没有降低。

其他输入同轮结果如下。七图是原始裁剪 ROI，真实公开视频为原生 720p，不能与上表的 1080p 三目标直接混算：

| 输入 | 直播帧数 | 原平均 / 当前平均 ms | 当前 P95 ms |
|---|---:|---:|---:|
| 七张原始困难图 | 7 | 7.37 / 6.84 | 8.98 |
| 七图派生运动序列 | 420 | 6.46 / 6.27 | 9.53 |
| TS 连续广播片段 | 60 | 9.24 / 8.53 | 9.63 |
| TS 公开留出片段 | 80 | 11.88 / 10.89 | 13.13 |

## 效果、抖动与边界

共处理 **987 帧**，其中 240 帧预热、747 帧直播；预热中 126 帧裁剪输入也可独立比较，因此共 **873 次新旧输出比较，全部逐字节一致**。没有失败帧。几何、投影宽度、ROI、保护 alpha 和输出状态相同；块数、调用数、线段数和采样点数量也逐帧一致。

七图实际参考广告合成全部逐像素一致，alpha 最大差值为 0。[查看原图、新旧合成及放大 1000 倍的差值](../outputs/block_lsd_release/seven_static/index.html)。本轮改变处理耗时，连续帧几何与 alpha 完全相同意味着输出抖动没有改变；既有广告侵线、草地槽表现也保持原状，不应将其描述为分割精度提升。

合成序列的 `motion_h` 来自独立于注入标定误差的真实生成运动。真实广播序列采用公开标注的 `H_t @ inverse(H_previous)`；这种外部运动不是独立测量，不能用它证明系统抵抗真实标定抖动的能力。真实视频缺少遮挡标注，输入为空遮挡图；七图缺少父线外部上下文和像素真值。

此次显式使用 `--external-motion`，构造器禁用内部运动估计；首帧、切镜或无矩阵时也不会退回 LK。仍计入白线模块现有缩略图/状态维护。对全部执行帧核查，内部运动估计诊断均为空。历史默认测试方式继续保留，真实视频在未指定此选项时仍可运行图像运动估计。

419 项回归测试通过，包含坐标映射和 LSD 输入字节一致性、120 组随机探针等价检查、遮挡/弱线回归、固定宽度和外部运动输入边界。数字仅适用于本机这些有限输入，不代表整场直播或其他硬件的持续耗时保证。

## 复现与证据

在仓库根目录，使用装有 CPU OpenCV 的 Python。公开输入按已有[标定数据说明](CALIBRATED_ROI_PIPELINE.md)和[留出数据说明](PUBLIC_HOLDOUT_V1.md)准备；禁止覆盖旧输出目录。

先单独导出基线（此命令导出后即退出）：

```text
python scripts/benchmarks/benchmark_realtime.py --create-snapshot --baseline-ref block-lsd-baseline-428e33d --snapshot outputs/block_lsd_baseline_428e33d/source_snapshot --snapshot-manifest outputs/block_lsd_baseline_428e33d/snapshot_manifest.json
```

再执行同输入对比：

```text
python scripts/benchmarks/benchmark_realtime.py --snapshot outputs/block_lsd_baseline_428e33d/source_snapshot --snapshot-manifest outputs/block_lsd_baseline_428e33d/snapshot_manifest.json --observers lsd --external-motion --live-frames 60 --preview-seven --output outputs/block_lsd_reproduced
python -m unittest discover -s tests -t . -v
```

只复测 1080p，可加 `--suites synthetic`。库默认算法不需要新增配置即可获得本轮优化；`--external-motion` 是测速脚本选项，业务中对应 `estimate_motion=False` 并传入外部 `motion_h`。

- [汇总](../outputs/block_lsd_release/summary.json)、[运行环境与源码 SHA 总报告](../outputs/block_lsd_release/report.json)、[基线来源清单](../outputs/block_lsd_baseline_428e33d/snapshot_manifest.json)、[测试日志](../outputs/block_lsd_unit_tests.txt)。
- 七图：[报告](../outputs/block_lsd_release/seven_static/report.json)、[逐帧记录](../outputs/block_lsd_release/seven_static/frames.jsonl)。
- 七图派生：[报告](../outputs/block_lsd_release/seven_derived/report.json)、[逐帧记录](../outputs/block_lsd_release/seven_derived/frames.jsonl)。
- TS 连续：[报告](../outputs/block_lsd_release/ts_worldcup/report.json)、[逐帧记录](../outputs/block_lsd_release/ts_worldcup/frames.jsonl)。
- 公开留出：[报告](../outputs/block_lsd_release/public_holdout/report.json)、[逐帧记录](../outputs/block_lsd_release/public_holdout/frames.jsonl)。
- 1080p 父线补充：[报告](../outputs/block_lsd_release/synthetic_parent_rescue/report.json)、[逐帧记录](../outputs/block_lsd_release/synthetic_parent_rescue/frames.jsonl)。
- 1080p 投影抖动：[报告](../outputs/block_lsd_release/synthetic_projection_jitter/report.json)、[逐帧记录](../outputs/block_lsd_release/synthetic_projection_jitter/frames.jsonl)。
- 1080p 变焦切镜遮挡：[报告](../outputs/block_lsd_release/synthetic_zoom_cut_occlusion/report.json)、[逐帧记录](../outputs/block_lsd_release/synthetic_zoom_cut_occlusion/frames.jsonl)。

源码快照可从 Git 重建，不重复发布整个快照目录。公开广播媒体留在本地缓存，本轮仅发布统计、逐帧数字记录和七图预览。
