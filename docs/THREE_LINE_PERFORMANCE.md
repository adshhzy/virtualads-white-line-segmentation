# 三线同现：长度、工作量与同步耗时

后续已补齐三观察进程下的单/双线同输入主测及反向复验，当前机器的独立实时配置推荐与完整边界见[观察进程数量对照](OBSERVER_WORKER_COMPARISON.md)。本页三线输入、源码和原始测量保持不变。

模块支持同帧的中线、左右禁区前沿三条父线，没有最多两条限制。父线提供位置和方向证据，输出仍只保护对应的三个业务子段。此次补充评测为工具增加 `--views three`，不修改分割算法、原生二进制或默认配置；原 one/two 视野保持原有结果。

## 长度如何影响计算

检测沿整条投影父线在扩展画面中的可见部分执行，而不是只沿需要保护的子段执行。默认块长为 160 px，重叠 24 px，步长 136 px；最后补一个覆盖末端的块，末端差值不超过 1 px 时不重复补块。可见长度小于 32 px 时不进行 LSD 观察，保护仍由有效投影及现有回退规则决定。

| 可见父线长度 | 默认块数 |
|---:|---:|
| 32–160 px | 1 |
| 300 px | 3 |
| 450 px | 4 |
| 600 px | 5 |
| 900 px | 7 |
| 1200 px | 9 |

每块是沿父线方向重采样的条带。默认法向半径为 `ceil(0.5 * max(width0, width1) + 16 + 6)`，满长块通常为 161 列。投影宽度约 4 px 时，每块约 161×49=7,889 个采样像素，重叠部分重复计入工作量。

因此三条各 300 px 的父线约需 9 块，与一条 1200 px 父线的块数相同。此例说明工作量不能仅按线数估算，不代表两种输入具有相同墙钟耗时：三条父线分别拟合，纹理和候选数量也会影响 LSD/证据筛选，输入复制、投影、进程通信及输出子段 alpha 另有成本。远景线变短、变细通常减少观察工作量，但过细、过短或模糊也会降低可用观测质量。

`observer_granularity="auto"` 在一条可观察父线时使用块组并行，在两条或三条时使用父线并行。当前常用 `observer_workers=2` 时，三个任务依次分配为 `center→0, left→1, right→0`；worker 0 顺序处理两条线。观察墙钟近似为 `max(T_center + T_right, T_left) + 通信开销`，不能按三条线的任务计时直接相加。设置 `observer_workers=3` 后三条父线可分别观察，但每帧的进程和 CPU 资源占用也增加。

## 当前版本实测

环境沿用 i9-14900KF、Windows、Python 3.12、NumPy 2.5.2、OpenCV 5.0.0。本次使用 1920×1080、30 fps 的已知标定合成全景，`projection_jitter` 场景包含弱漆、缺漆、浅色土斑及输入标定扰动；不是真实直播。three 视野使用原合成全景，不进行额外放大。默认 zoom/cut 场景可能使左线出画，连续三线测量显式选择 `projection_jitter`。

两种配置均采用 18 帧显式线宽预热、4 个常驻独立帧进程、原生证据及 alpha、`auto/minimal`、块组大小 2、关闭未使用的不确定性诊断。唯一待比较的观察配置是每帧 2 或 3 个观察进程。每组 600 个相同输入，按至多四帧分批，每批先逐帧独占调用，再由最多四个业务线程同时同步调用；每帧均处理。30 fps 是合成时间戳，四线程突发不是 30 fps 节拍回放。复制、内部通信、资源等待及返回数组计入完整调用耗时。输入生成、相机估计、启动准备、广告合成、评分与写盘不计入。

每帧实际观察到三条父线，并输出三个目标子段的保护 alpha。长度与工作量如下，长度取独立生成的投影真值；输入标定扰动为刚性像素变换，不改变长度，本场景父线均完整入画。

| 父线 | 可见父线长度范围 / px | 保护子段长度范围 / px | 每帧块数 / LSD 次数 |
|---|---:|---:|---:|
| 中线 | 816.94–837.37 | 219.62–225.11 | 6 |
| 左禁区前沿 | 485.09–497.26 | 175.95–180.37 | 4 |
| 右禁区前沿 | 485.11–497.21 | 175.96–180.35 | 4 |

合计每帧 14 块、14 次 LSD、110,446 个条带采样像素，重叠重复计入。两种进程配置、独占及并发四路的实际工作量逐帧一致。

以下均为完整同步调用，单位 ms：

| 每帧观察进程 / 调用方式 | 均值 | P95 | P99 | 最大 | ≥10 ms |
|---|---:|---:|---:|---:|---:|
| 2，逐帧独占 | 9.540 | 10.101 | 10.425 | 11.092 | 51/600 |
| 2，四线程同时调用 | 10.517 | 11.500 | 12.041 | 12.825 | 510/600 |
| 3，逐帧独占 | 6.873 | 7.390 | 7.827 | 8.060 | 0/600 |
| 3，四线程同时调用 | 8.232 | 9.664 | 10.146 | 10.395 | 10/600 |

三观察进程使本场景并发均值减少约 21.7%，达到 P95 <10 ms，但 P99 仍高于 10 ms，也不保证每次调用都低于 10 ms。两进程并发最长连续慢帧为 37，三进程为 1，完整分布保留。这里的逐帧独占仍是独立模式经过帧进程的同步调用，不是 ordered 模式的排序等待测量。

四线程同时调用时的阶段均值如下。worker 子阶段嵌套在调用端的往返等待中，不能重复累加：

| 阶段 / ms | 2 观察进程 | 3 观察进程 |
|---|---:|---:|
| 调用端输入复制 | 0.826 | 0.872 |
| 调用端处理槽入口等待 | 0.155 | 0.113 |
| 调用端 worker 往返，包含计算及内部通信 | 9.246 | 7.010 |
| 调用端结果数组复制 | 0.152 | 0.080 |
| worker 内部父线观察 | 7.172 | 5.004 |
| worker 内部投影 | 0.596 | 0.592 |
| worker 内部位置修正 | 0.233 | 0.235 |
| worker 内部 alpha 栅格化 | 0.429 | 0.428 |

实际槽位容量等待两组均为零，入口行仍含锁与调度开销。主要差别落在父线观察，不能把全部收益解释为少复制输入、少采样或丢弃目标。

## 接入选择与证据

当前 `observer_workers=2` 已能处理三线，三线较短不会触发失败。若该硬件上的三线延迟同样需要 P95 <10 ms，可在创建核心时显式设置 `observer_workers=3`、`observer_execution="process"`，保留 `observer_granularity="auto"`；接口、线宽档案和目标定义均不改变。运行中不要直接改现有池的构造配置，应在全部在途调用结束后关闭并重建实例。

四个独立帧进程配置下，最多会由 8 个增加到 12 个观察进程；启动与内存成本另计，单/双线场景的收益不能从本次三线实验外推。默认配置没有被改动，仍由调用方显式选择。

两组各有 600 帧，均零失败、零丢帧、三目标完整输出。每组独占与并发的几何、状态、bbox、两张 alpha 的 shape/dtype/SHA 完全一致；两组间对同一 600 个输入的完整输出及所有实测工作量计数也完全一致。执行源起止 SHA、本机原生二进制和两组输入均已核对；两组使用相同源码，只改变观察进程数。三线视野测试还确认原 one/two 变换保持不变。

补充入口与三线几何检查后，[607 项原生预加载回归](../outputs/three_line_runtime_tests.txt)全部通过（38.870 秒）；核心包没有代码修改。

- [三线并排预览与耗时索引](../outputs/three_line_runtime/index.html)、[完整核对摘要](../outputs/three_line_runtime/summary.json)、[离线摘要工具](../outputs/three_line_runtime/summarize.py)。
- 2 观察进程：[汇总](../outputs/three_line_runtime/observers2/report.json)、[执行起点](../outputs/three_line_runtime/observers2/execution_start.json)、[数据集报告](../outputs/three_line_runtime/observers2/synthetic_1920x1080_three_line/report.json)、[完整逐帧记录](../outputs/three_line_runtime/observers2/synthetic_1920x1080_three_line/frames.jsonl)。
- 3 观察进程：[汇总](../outputs/three_line_runtime/observers3/report.json)、[执行起点](../outputs/three_line_runtime/observers3/execution_start.json)、[数据集报告](../outputs/three_line_runtime/observers3/synthetic_1920x1080_three_line/report.json)、[完整逐帧记录](../outputs/three_line_runtime/observers3/synthetic_1920x1080_three_line/frames.jsonl)。

## 复现

在仓库根目录运行，并为每次试验使用新的输出目录：

```text
python scripts/benchmarks/benchmark_independent_latency.py --output outputs/three_line_trial2 --suites synthetic --views three --case projection_jitter --live-frames 600 --warmup-frames 18 --backend native --observer-workers 2 --observer-execution process --prepare-inputs --review --core-options-json '{"independent_workers":4,"observer_granularity":"auto","tile_group_size":2,"diagnostics_level":"minimal","raster_backend":"native","observer_options":{"backend":"native","compute_uncertainty":false}}'
```

三观察进程运行保持其余参数相同，将 `--observer-workers` 改为 `3`，指定新的输出目录，另加 `--reference-records outputs/three_line_trial2` 核对同一输入的完整输出。该参数改变每帧观察进程数量，不改变外部同步接口或父线/子段定义。

历史 `ten_ms_final` 的三线结果属于早期 ordered 核心与另一份源码，不用于充当当前独立模式的测量。已有单/双线数字使用其他场景，不与本次三线数字作同输入的线数归因比较。
