# 分块并行与实时诊断摘要

本轮以 `independent-latency-v2`（`015aa60`）为完整基线。保留所有 LSD 块、原采样、候选评分与平局规则、全线去重、鲁棒加权 SVD 和两张 alpha；只改变同一帧的任务分配与可选诊断内容。相机标定和运动仍由调用方提供，接口保持同步，每一帧均处理并返回自己的结果。

## 执行方式

默认 `observer_granularity="parent"`、`diagnostics_level="full"` 保留已有接口。实时配置可显式选择 `observer_granularity="auto"`：只有一条可见父线时使用块组并行，至少两条可见父线时沿用父线并行。路由只改变任务分配，不改变检测块与拟合。仍可显式选择 `"tile_group"` 强制分组，用于消融和特定场景验证。每个进程一次接收自己的任务包，避免为每块增加一次跨进程往返。

执行完成后按原父线和块序号合并全部候选，再执行同一套去重与拟合。进程完成顺序不能影响采样顺序或先到优先的评分平局规则。串行和分块并行共享准备、逐块观察、合并拟合子函数。

如果某条父线的全部块自然位于同一观察进程，该进程可直接调用相同的合并拟合函数；帧进程只拟合尚未完成的父线。每个观察进程仍只接收一次任务包并返回一次完整响应。另试验过在预算内集中短线的调度，短测没有取得双线收益，已默认关闭；正式配置使用原像素负载均衡。

`diagnostics_level="minimal"` 保留几何、两张 alpha、置信度、状态、工作量汇总与计时，减少逐块诊断字典及完整预热历史的创建和传输。它不会省略任何检测块；完整诊断模式仍供效果审阅和故障定位。错误仍明确抛出并保留必要信息，不通过丢帧掩盖失败。

## 对照边界

本轮不调整阈值、不减少块数、不跳过输入帧，不省略 `raw_protection_alpha`，不修改调用者的 GC、OpenCV、BLAS 或系统设置。所有复制、内部任务通信、合并和结果返回都计入同步调用耗时。资源启动和 metadata-only 缓冲准备单列。

评测先逐帧独占，再模拟最多四个线程同时同步调用。除 P95 外，记录 P99、最大值、达到或超过 10 ms 的比例，以及按输入源序号排列的最长连续慢帧和慢帧长度分布。父线任务、块组计时和 worker 核心属于嵌套分解，不能重复累加。

七张实拍原图是裁剪 ROI，派生连续帧不能替代真实直播验证。1080p 单/双线长序列使用已知标定的合成视野；计时不包含相机估计、视频解码、广告绘制或评分写盘。实际收益和限制以本轮同输入实测为准。

## 基线保存

完整原始快照与逐文件 SHA 独立保留，运行对照使用另一个副本。只在运行副本中将评测 driver 和共同辅助文件替换为本轮同版，并逐项记录覆盖前后的 SHA；`white_line` 基线包和其余来源文件保持原始字节。两边使用同一个已校验的原生二进制，避免把本轮纯执行结构改动和编译器差异混在一起。

原始快照包含 316 份来源文件，保持 `015aa60` 的字节。运行副本只应用记录在 overlay 账本中的评测脚本覆盖；生成器和输入记录继续逐项核对。原生二进制与整份运行副本不发布，源码可由该 Git 提交恢复。

## 接入参数

下例根据[单/双线同输入主测与反向复验](OBSERVER_WORKER_COMPARISON.md)更新为当前机器上独立模式的推荐 `observer_workers=3`。下文原有发布测量使用 2 个观察进程，数据仍按当时配置保留；此次没有改变构造默认值或检测算法。三进程多驻留 4 个观察进程，双线第三进程通常不接帧任务，收益与代价见新报告。

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter

core = FullLineSegmenter(
    width_profile=profile,
    estimate_motion=False,
    independent_workers=4,
    observer_workers=3,
    observer_execution="process",
    observer_granularity="auto",
    tile_group_size=2,
    diagnostics_level="minimal",
    raster_backend="native",
    observer_options={"backend": "native", "compute_uncertainty": False},
)
core.start_observers(
    processing_mode="independent",
    frame_shape=(1080, 1920, 3),
    occlusion_dtype="uint8",
)
processor = SynchronousOrderedSegmenter(core, processing_mode="independent")
result = processor.process(image, frame_id, timestamp_ms,
    world_to_image=H, occlusion_mask=foreground_mask)
```

块组大小是分配上限，短线可能进一步拆分以使用可用进程；它不会改变 LSD 块长或重叠量。每个观察进程在本次任务包中复用检测器和图像上下文。结果归并按原块编号进行，调度顺序不参与候选评分。

`tile_group` 和 `auto` 的块组路径需要 LSD 与 process 执行方式；只有一个观察 worker 时回到同一串行子函数。两种 `processing_mode` 仍共享单帧实现。有序模式继续使用原运动补偿和历史门控，独立模式不读写帧间历史。

| 内容 | full | minimal |
|---|---|---|
| 几何、状态、两张 alpha | 保留 | 保留 |
| 置信度、支持度、必要历史门控 | 保留 | 保留 |
| 实际块数、采样像素数、LSD 次数与证据统计 | 保留 | 保留汇总 |
| 阶段计时 | 保留 | 保留汇总 |
| 逐块详细列表、重复观察几何和完整预热线宽历史 | 保留 | 不返回 |

采样像素统计包含重叠块的实际工作量，不能当作原图中不重复的像素面积。精简模式在 worker 构建阶段减少诊断对象，内部传输使用更紧凑的输出描述符；对外仍返回相同结果类型及由调用方独立持有的数组。后续调用、模式切换和关闭不会改写已返回的 alpha。

构造配置在进程创建时固定。普通参数变更应收齐在途调用后重建实例；已有的空闲模式切换和显式线宽冻结接口保持可用。Windows 入口继续需要 `if __name__ == "__main__":` 保护。原生内核构建方法沿用[上一版说明](INDEPENDENT_LATENCY.md)。

## 正式测量与消融

环境沿用 i9-14900KF、Windows、Python 3.12.14、NumPy 2.5.2、OpenCV 5.0.0。下表为 1080p、已知标定、每种视野 600 帧的四调用突发完整同步延迟，单位 ms。输入生成、固定宽度预热、显式进程和缓冲准备、评分写盘在计时外；每帧复制、内部通信、检测、合并拟合和返回均在计时内。原始首帧、切镜和慢帧全部保留。

`auto + minimal` 为当前源码的 primary 正式运行；单线 600 帧实际均路由到 `tile_group`，双线 600 帧实际均路由到 `parent`。强制分组 full/minimal 是加入 auto 之前的 group-only 源码消融，不能描述成当前源码只切换一个参数的同轮结果。该消融的源码差异、完整执行源 SHA 和从 `015aa60` 干净重建后的匹配证明均独立保留。

| 视野 / 配置 | 均值 | P95 | P99 | 最大 | ≥10 ms | 最长连续慢帧 |
|---|---:|---:|---:|---:|---:|---:|
| 单线，015 基线 | 8.469 | 9.185 | 10.501 | 15.140 | 12/600（2.00%） | 3 |
| 单线，强制分组 full | 7.058 | 8.074 | 8.729 | 12.983 | 4/600（0.67%） | 4 |
| 单线，强制分组 minimal | 6.820 | 7.920 | 8.557 | 9.708 | 0/600（0%） | 0 |
| **单线，auto + minimal，primary** | **6.906** | **8.316** | **11.431** | **12.287** | **20/600（3.33%）** | **20** |
| 双线，015 基线 | 9.441 | 10.736 | 12.287 | 16.852 | 89/600（14.83%） | 5 |
| 双线，强制分组 full | 9.676 | 11.000 | 13.502 | 16.919 | 149/600（24.83%） | 11 |
| 双线，强制分组 minimal | 9.326 | 10.549 | 12.197 | 15.020 | 79/600（13.17%） | 4 |
| **双线，auto + minimal，primary** | **9.022** | **9.894** | **11.391** | **16.616** | **24/600（4.00%）** | **3** |

强制块组并行在单线有明显收益，但在双线 full 下退化，因此没有把它作为所有场景的实时配置。当前 auto 双线改善了均值、P95、P99、慢帧比例和最长慢帧 run；单线均值及 P95 改善，但 primary 的 P99 和慢帧比例比基线更差。不能用较早强制分组 minimal 的零慢帧替换当前 primary，也不能只据 P95 宣称每帧均低于 10 ms。

慢帧定义为完整同步调用 `>=10 ms`；连续性按数据集的 `input_seq` 源顺序计算，不按线程完成先后计算。primary 单线的 20 个慢帧形成一个长度为 20 的 run，序号为 568–587。双线的 run 长度分布及所有逐帧值保存在正式审核 JSON 中。

### 单线异常窗口

`input_seq=568–587` 在 primary 的四调用突发中全部超过 10 ms，窗口均值 11.140 ms；此前强制分组 minimal 对完全相同的 20 个输入均值为 6.531 ms，最大 7.686 ms，无慢帧。primary 在窗口外的 580 帧也没有达到 10 ms 的 burst 调用。

| 同输入窗口的均值 / ms | primary auto | 先前强制分组 minimal |
|---|---:|---:|
| 完整 burst 调用 | 11.140 | 6.531 |
| worker 核心 | 8.676 | 4.900 |
| 白线观察 | 6.466 | 3.922 |
| 投影 | 1.144 | 0.497 |
| 输入复制 | 1.240 | 0.963 |
| lane 锁等待 | 0.094 | 0.064 |
| 返回延迟 | 0.556 | 0.285 |

容量等待均为零。主要增加位于 worker 处理及多个内部阶段，输入复制和返回延迟也有增加，不能把此窗口解释成单纯的槽位容量或入口锁等待。逐帧独占在同一窗口也有 13 个慢帧，最大 21.398 ms；窗口外无独占慢帧。记录只定位到了 elapsed 增加的位置，没有 GC 或系统负载证据可以解释本次异常原因。

本次 primary 保持完整保留。单线同源码、同输入只额外重复验证一次，作为独立补充运行：

| 单线 600 帧 | 均值 ms | P95 ms | P99 ms | 最大 ms | ≥10 ms | 最长连续慢帧 |
|---|---:|---:|---:|---:|---:|---:|
| primary，逐帧独占 | 6.079 | 6.633 | 10.584 | 21.398 | 13/600 | 5 |
| 唯一重复，逐帧独占 | 5.839 | 6.348 | 6.759 | 7.772 | 0/600 | 0 |
| primary，四调用突发 | 6.906 | 8.316 | 11.431 | 12.287 | 20/600 | 20 |
| 唯一重复，四调用突发 | 6.661 | 7.830 | 8.637 | 9.408 | 0/600 | 0 |

重复中未复现 568–587 的连续慢帧，但这不能解释 primary 异常的原因，也不构成追认 GC 或系统负载的证据。两组结果和来源记录都保留，重复的零慢帧不替换 primary 的 20 连慢帧。

## 一致性与验收边界

基线、group-only full、group-only minimal 和当前 auto minimal 各运行原 7 张 ROI、168 帧照片派生、48 帧短合成序列和 1200 帧长合成序列，共享 1423 个输入。六份 strict audit 均核对 source-start/end、同版评测 driver/生成器、构建 SHA、逐帧完整输入与输出记录，以及 serial/burst 两种调用方式。

每帧还对照基线与候选的四路实测工作量：totals 和每条父线的 14 类计数，包括实际检测块、采样像素、LSD 调用、候选与去重、配对/单边及 native fallback。全部计数一致，正式运行没有不可用计数，不能用“输出碰巧相同”掩盖少检测或少采样。`lsd_call_source` 的 explicit/aggregate 记录方式和计时不参与计数相等比较。

三种候选各自的 1423 帧几何、状态、bbox、数组 shape/dtype/SHA 与基线一致；每种候选另有 40 组精选原图/参考广告/alpha 拼图的 JPG 逐对同 SHA。没有丢帧或失败。这里的参考广告覆盖全图，仅用于检查合成差异，不是生产广告布局；七张实拍为裁剪上下文，照片派生和合成连续帧不能替代真实直播验收。

最终原生预加载回归为 **606 项，38.550 秒全部通过**，并完成 wheel 构建、仓库外解包导入和原生缺失回退检查。除上述 1423 个正式输入外，另有 600 帧同输入重复验证；其输出及工作量也全部一致，零失败、零丢帧。重复不并入主表，也不改变 primary 指标。

## 复现与证据

```text
python scripts/benchmarks/benchmark_independent_latency.py --output outputs/my_tiles_check --backend native --observer-workers 2 --observer-execution process --derived --review --prepare-inputs --core-options-json '{"independent_workers":4,"observer_granularity":"auto","tile_group_size":2,"diagnostics_level":"minimal","raster_backend":"native","observer_options":{"backend":"native","compute_uncertainty":false}}'
```

完整 JSON 使用单引号，适用于 PowerShell 与 POSIX shell；长测另加 `--suites synthetic --live-frames 600`。冻结线宽预热为 18 帧，帧率 30，种子 20261030。基线由 `015aa60` 完整提交导出只读原始源快照，再建立独立运行副本；原生内核显式构建，并将同一份已核验的本机二进制及构建记录用于两侧。准备工具只覆盖运行副本中的共同评测脚本并核对 overlay，其余基线来源保持原字节。原始快照本地目录为 `outputs/independent_tiles_baseline_015aa60`，整目录、运行副本和平台二进制不发布。

- 基线准备：[原始逐文件清单](../outputs/independent_tiles_baseline_manifest.json)、[评测覆盖账本](../outputs/independent_tiles_baseline_overlay.json)、[准备摘要](../outputs/independent_tiles_baseline_summary.json)、[准备工具](../outputs/prepare_independent_tiles_baseline.py)。
- 最终来源：[当前源码/两次正式运行/原生构建/测试/wheel SHA 核验](../outputs/independent_tiles_release/release_source_checks.json)、[同一原生二进制的构建记录](../outputs/independent_10ms_release/native_build.json)。
- group-only 消融来源：[相对 015 的源码 patch](../outputs/independent_tiles_group_only_source.patch)、[完整执行源指纹](../outputs/independent_tiles_group_only_source.json)、[干净重建及四份旧报告源码匹配验证](../outputs/independent_tiles_group_only_rebuild.json)。这些记录解释消融与最终 auto 的源码差异，不把 probe 或中间源码结果当作当前正式测量。
- 验证：[606 项原生预加载测试](../outputs/independent_tiles_unit_tests.txt)、[wheel 构建日志](../outputs/independent_tiles_wheel_build.txt)、[仓库外导入与原生缺失回退](../outputs/independent_tiles_release/wheel_import.json)。

### 六份正式并排审核

| 候选 | 七图与短序列，共 223 帧 | 单/双线长测，共 1200 帧 |
|---|---|---|
| 强制分组 full，group-only 源码 | [并排预览](../outputs/independent_tiles_release/compare_full/index.html) / [strict audit](../outputs/independent_tiles_release/compare_full/audit.json) | [并排预览](../outputs/independent_tiles_release/stress_compare_full/index.html) / [strict audit](../outputs/independent_tiles_release/stress_compare_full/audit.json) |
| 强制分组 minimal，group-only 源码 | [并排预览](../outputs/independent_tiles_release/compare_minimal/index.html) / [strict audit](../outputs/independent_tiles_release/compare_minimal/audit.json) | [并排预览](../outputs/independent_tiles_release/stress_compare_minimal/index.html) / [strict audit](../outputs/independent_tiles_release/stress_compare_minimal/audit.json) |
| auto minimal，当前 primary | [并排预览](../outputs/independent_tiles_release/compare_auto_minimal/index.html) / [strict audit](../outputs/independent_tiles_release/compare_auto_minimal/audit.json) | [并排预览](../outputs/independent_tiles_release/stress_compare_auto_minimal/index.html) / [strict audit](../outputs/independent_tiles_release/stress_compare_auto_minimal/audit.json) |

单线重复另有[subset 并排审核](../outputs/independent_tiles_release/repeat_compare_single/index.html)及[审核 JSON](../outputs/independent_tiles_release/repeat_compare_single/audit.json)。该审核仅取基线 1200 帧 root 中的单线 600 帧数据集，与重复的单线 600 帧比较，核对完整输入、输出、四路工作量、摘要、来源及 3 对 JPG；明确标记 `subset_scope`，没有把 1200 帧整体总数与 600 帧相等比较，也没有改写原始 root 报告。

### 完整正式记录

下表列出双方汇总、启动准备、全部数据集报告和 JSONL；审核页引用的精选 JPG 一并保留，原始全帧缓存与平台二进制不发布。

| 批次 | 汇总 / 启动 | 数据集报告 / 完整逐帧记录 |
|---|---|---|
| 基线 223 | [汇总](../outputs/independent_tiles_release/baseline/report.json) / [启动](../outputs/independent_tiles_release/baseline/execution_start.json) | [七图](../outputs/independent_tiles_release/baseline/seven_static/report.json) / [逐帧](../outputs/independent_tiles_release/baseline/seven_static/frames.jsonl)；[派生](../outputs/independent_tiles_release/baseline/seven_derived/report.json) / [逐帧](../outputs/independent_tiles_release/baseline/seven_derived/frames.jsonl)；[单线](../outputs/independent_tiles_release/baseline/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/baseline/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/baseline/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/baseline/synthetic_1920x1080_two_line/frames.jsonl) |
| 基线 1200 | [汇总](../outputs/independent_tiles_release/stress_baseline/report.json) / [启动](../outputs/independent_tiles_release/stress_baseline/execution_start.json) | [单线](../outputs/independent_tiles_release/stress_baseline/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_baseline/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/stress_baseline/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_baseline/synthetic_1920x1080_two_line/frames.jsonl) |
| 分组 full 223 | [汇总](../outputs/independent_tiles_release/full/report.json) / [启动](../outputs/independent_tiles_release/full/execution_start.json) | [七图](../outputs/independent_tiles_release/full/seven_static/report.json) / [逐帧](../outputs/independent_tiles_release/full/seven_static/frames.jsonl)；[派生](../outputs/independent_tiles_release/full/seven_derived/report.json) / [逐帧](../outputs/independent_tiles_release/full/seven_derived/frames.jsonl)；[单线](../outputs/independent_tiles_release/full/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/full/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/full/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/full/synthetic_1920x1080_two_line/frames.jsonl) |
| 分组 full 1200 | [汇总](../outputs/independent_tiles_release/stress_full/report.json) / [启动](../outputs/independent_tiles_release/stress_full/execution_start.json) | [单线](../outputs/independent_tiles_release/stress_full/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_full/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/stress_full/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_full/synthetic_1920x1080_two_line/frames.jsonl) |
| 分组 minimal 223 | [汇总](../outputs/independent_tiles_release/minimal/report.json) / [启动](../outputs/independent_tiles_release/minimal/execution_start.json) | [七图](../outputs/independent_tiles_release/minimal/seven_static/report.json) / [逐帧](../outputs/independent_tiles_release/minimal/seven_static/frames.jsonl)；[派生](../outputs/independent_tiles_release/minimal/seven_derived/report.json) / [逐帧](../outputs/independent_tiles_release/minimal/seven_derived/frames.jsonl)；[单线](../outputs/independent_tiles_release/minimal/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/minimal/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/minimal/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/minimal/synthetic_1920x1080_two_line/frames.jsonl) |
| 分组 minimal 1200 | [汇总](../outputs/independent_tiles_release/stress_minimal/report.json) / [启动](../outputs/independent_tiles_release/stress_minimal/execution_start.json) | [单线](../outputs/independent_tiles_release/stress_minimal/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_minimal/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/stress_minimal/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_minimal/synthetic_1920x1080_two_line/frames.jsonl) |
| auto primary 223 | [汇总](../outputs/independent_tiles_release/auto_minimal/report.json) / [启动](../outputs/independent_tiles_release/auto_minimal/execution_start.json) | [七图](../outputs/independent_tiles_release/auto_minimal/seven_static/report.json) / [逐帧](../outputs/independent_tiles_release/auto_minimal/seven_static/frames.jsonl)；[派生](../outputs/independent_tiles_release/auto_minimal/seven_derived/report.json) / [逐帧](../outputs/independent_tiles_release/auto_minimal/seven_derived/frames.jsonl)；[单线](../outputs/independent_tiles_release/auto_minimal/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/auto_minimal/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/auto_minimal/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/auto_minimal/synthetic_1920x1080_two_line/frames.jsonl) |
| auto primary 1200 | [汇总](../outputs/independent_tiles_release/stress_auto_minimal/report.json) / [启动](../outputs/independent_tiles_release/stress_auto_minimal/execution_start.json) | [单线](../outputs/independent_tiles_release/stress_auto_minimal/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_auto_minimal/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_tiles_release/stress_auto_minimal/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_tiles_release/stress_auto_minimal/synthetic_1920x1080_two_line/frames.jsonl) |
| 唯一单线重复 600 | [汇总](../outputs/independent_tiles_release/repeat_single_auto_minimal/report.json) / [启动](../outputs/independent_tiles_release/repeat_single_auto_minimal/execution_start.json) | [单线](../outputs/independent_tiles_release/repeat_single_auto_minimal/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_tiles_release/repeat_single_auto_minimal/synthetic_1920x1080_one_line/frames.jsonl) |
