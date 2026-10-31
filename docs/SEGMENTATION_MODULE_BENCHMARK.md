# 白线模块独立耗时（2026-10-29）

当前最新结果与显式原生/进程配置见[10 ms 模块说明](TEN_MS_MODULE.md)，本页继续保留当时的独立复测记录。

本页保留分块辅助计算优化前的历史复测。最新同轮结果、外部运动模式及基线见[分块 LSD 提速说明](BLOCK_LSD_PERFORMANCE.md)：1080p 默认 LSD/EMA 平均 22.00 → 19.91 ms，P95 23.28 → 21.37 ms。

当前验收范围仅为白线模块：外部提供原图、相机投影和所需先验，模块完成 ROI 投影/重采样、全父线观察、加权拟合、时序稳定和规定子段的 `protection_alpha`。相机参数估计由调用方的独立系统负责；广告合成和 CPU/GPU 流水线不属于本项速度指标。

## 本次复测

使用现有算法和现有独立基线，在同一进程轮换比较。三个原生 1920×1080 合成场景同时含三个目标，分别覆盖父线补充证据、投影抖动、变焦/切镜/遮挡。每场景 18 帧线宽预热、60 帧逐帧处理，共 234 个输入、180 个计时帧。首帧和切镜帧均保留，没有删去慢帧。

纯 CPU 运行，OpenCV 单线程，没有使用 NVIDIA GPU。以下均为完整模块 `process` 的实际墙钟耗时，毫秒/帧：

| 方法 | 优化前平均 | 当前平均 | 当前 P95 | 当前最慢帧 |
|---|---:|---:|---:|---:|
| 默认 LSD + EMA | 25.92 | **21.97** | **23.47** | 24.48 |
| 可选 profile + EMA | 20.54 | **14.51** | **15.27** | 15.71 |

30 fps 的单帧预算为 33.33 ms，25 fps 为 40 ms；本轮两种方法的 180 个计时帧均未超出。默认 LSD 在这组输入上的模块预算有余量。两种方法分别与自己的优化前版本比较，180 帧的几何、宽度及输出数组全部逐字节相同。

## 输入与计时边界

输入含 `world_to_image`（场地平面→当前图像）、独立 `motion_h`（上帧图像→当前图像）、前景遮挡图和预热冻结的线宽档案。本轮两个矩阵均直接来自合成数据；不会在线求解相机标定，也不会运行 LK/RANSAC。两种矩阵含义不同，不能将 `motion_h` 当成镜头内外参。

`FullLineSegmenter` 本身接收给定的 `K/w2c` 或 `world_to_image`，不求解镜头参数。其可选 LK 是帧间图像对齐；如果实际只给投影标定、未提供独立运动矩阵且保留默认光流，须将这项模块内开销单独列出，不应称为相机参数估计。本轮明确采用外部对齐输入的条件。

计入：参数校验、父线/子段投影、ROI 重采样、共享灰度/遮挡处理、LSD 或剖面观察及拟合、时序跟踪、局部保护 alpha、现有缩略图和状态维护。

不计入：输入生成/读取/解码、相机参数估计、外部运动估计、前景分割、线宽预热、广告合成、GPU、IPC、评分/SHA 校验和文件写入。场景生成与参数准备都发生在计时区间外；计时区间内实际重新处理当前帧，未复用预计算分割结果。

本次为已有实现的独立复测，后续以此类单模块口径判断速度；之前包含合成的 37–38 fps 不作为白线模块的速度。

## 复现与证据

已有基线快照时，在仓库根目录使用 CPU 视觉环境运行：

```text
python scripts/benchmarks/benchmark_realtime.py --suites synthetic --live-frames 60 --output outputs/segmentation_only_reproduced
```

新克隆第一次运行，先单独执行 `python scripts/benchmarks/benchmark_realtime.py --create-snapshot` 从 Git 导出并校验 b509909。该命令只创建快照；随后再执行上面的计时命令。每次使用新的输出目录。

- [180 帧汇总](../outputs/segmentation_only_20261029/summary.json)；[运行时、源码 SHA 与总报告](../outputs/segmentation_only_20261029/report.json)。
- 父线补充：[报告](../outputs/segmentation_only_20261029/synthetic_parent_rescue/report.json)、[逐帧记录](../outputs/segmentation_only_20261029/synthetic_parent_rescue/frames.jsonl)。
- 投影抖动：[报告](../outputs/segmentation_only_20261029/synthetic_projection_jitter/report.json)、[逐帧记录](../outputs/segmentation_only_20261029/synthetic_projection_jitter/frames.jsonl)。
- 变焦切镜遮挡：[报告](../outputs/segmentation_only_20261029/synthetic_zoom_cut_occlusion/report.json)、[逐帧记录](../outputs/segmentation_only_20261029/synthetic_zoom_cut_occlusion/frames.jsonl)。
