# 独立模式：单帧计算与并发等待

后续已完成 2/3 观察进程的单/双线同输入主测和反向复验，当前机器的独立实时配置推荐显式使用 3 个观察进程，见[观察进程数量对照](OBSERVER_WORKER_COMPARISON.md)。本页 v2 参数与数字均为历史记录，不替换成新配置的结果。

本页保留 `independent-latency-v2` 的历史测量。后续块组并行、精简诊断及 `auto` 路由的当前验收见[块组说明](TILE_GROUPS.md)。

本轮保留 `independent-frames-v1`（`bffc10c`）作完整基线，优化单线、双线的独立逐帧路径。相机参数、帧间运动和遮挡仍由调用方提供；计时不包含相机估计、视频解码、广告合成、输入生成或评分写盘。ROI 投影、LSD 观察、加权 SVD、保护几何和 alpha 输出属于模块计时。

## 原因与计时口径

旧版单线四线程虽然没有观察池锁等待，仍共用一个 Python 解释器。大量小型 NumPy/OpenCV 调用、C 证据回调、样本字典和几何构造会竞争执行机会。双线另外共享同一个父线观察进程池，整组观察在锁内执行；后到帧会等待前一帧使用该池。

独立模式的完整同步调用耗时必须区分：

1. 调用端入口、获取处理槽位、验证与复制输入。
2. 请求发送、worker 执行、回复传输，以及结果复制。
3. worker 内部的验证、相机投影、ROI 采样、LSD、证据筛选、鲁棒 SVD、位置修正和 alpha 生成。

`frame_roundtrip` 已包含 worker 执行及其内部观察 IPC；`worker_pipeline` 是该区间的嵌套分解，不能再次相加。LSD、采样、SVD 子计时是父线任务耗时，多个父线并行时其总和也不能当作整帧耗时。单帧独占测试给出无其它帧竞争的墙钟处理时间；从墙钟时间中减去锁等待不能得到纯 CPU 时间。Windows 调用线程 CPU 计数可能量化为 0 或 15.625 ms，仅供诊断，且不包含子进程 CPU。

## 改动

- 每个同步调用租用一个常驻完整帧进程，拥有私有解释器和输入/输出缓冲；调用线程自己发送、等待、接收自己的结果，没有后台调度线程或 Future。
- 双线的父线观察仍并行。修复按区域索号取模导致中线与右侧线在两个 worker 配置下落到同一进程的问题，改按可见任务分配，输出身份保持。
- 内层观察器借用外层同一份只读共享输入，减少一次全帧复制。通过上下文作用域和读者确认管理借用，resize 和释放前收齐全部内层读者。
- alpha 通过共享输出传输，返回前复制为调用者独立持有的数组；后续帧和关闭操作不会改变已返回结果。
- 显式预启动固定常量的 SVD、det、inv、unique，提前支付 NumPy 延迟导入。按分辨率和 mask 类型预分配、触页和映射工作内存，不检测任何图像，也不缓存待测输出。
- 不再逐帧深拷贝启动诊断；区分槽位入口锁等待和真实容量等待。
- 可选原生 alpha 使用严格浮点顺序。对已证明只能输出精确零的区域跳过逐像素运算，其余像素保持原算式，极端范围使用完整循环或原 NumPy 回退。
- 直播位置观察不再生成未使用的测宽导出；公开观察器和线宽预热仍默认保留完整测宽证据。协方差诊断可显式关闭，几何、样本权重、置信度和门控保持；自适应跟踪禁止关闭所需协方差。
- 直播原生候选使用内部矩阵协议，保持原评分、顺序和平局规则，只为去重后保留的点创建拟合数组。公开候选接口、Python 回退及预热完整记录协议不变。
- 鲁棒 SVD 仅在已证明全体样本一致支持的条件下省去冗余分块种子；IRLS 仅在权重逐字节固定时提前结束，最终拟合仍用原 NumPy SVD。复用本帧相同方向/法向量，并移除几何构造校验中不必要的 `np.r_` 临时拼接。

## 实时配置

默认 `processing_mode="ordered"`、`independent_workers=0`、`raster_backend="python"` 保持兼容。以下配置显式启用独立加速；物理线宽档案在此之前完成预热和冻结。

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter

core = FullLineSegmenter(
    width_profile=profile,
    estimate_motion=False,
    independent_workers=4,
    observer_workers=2,
    observer_execution="process",
    raster_backend="native",
    observer_options={"backend": "native", "compute_uncertainty": False},
)
startup = core.start_observers(
    processing_mode="independent",
    frame_shape=(1080, 1920, 3),
    occlusion_dtype="uint8",  # 无遮挡图时传 None；有图时与实际 dtype 一致
)
processor = SynchronousOrderedSegmenter(core, processing_mode="independent")
result = processor.process(image, frame_id, timestamp_ms,
    world_to_image=H, occlusion_mask=foreground_mask)
```

Windows 创建进程的业务入口仍需 `if __name__ == "__main__":` 保护。资源预启动和准备在直播前显式执行并单列耗时；每个直播帧的输入复制、IPC、计算和结果复制全部保留在调用计时中。分辨率或 mask 类型变更会安全重建资源，其开销也包含在发生变更的帧中。

该配置最多四帧计算并行，双线时共四个帧进程及八个父线观察进程。1080p、uint8 遮挡下，共享工作缓冲上限约 221.48 MiB，其中共享输出约 189.84 MiB；另有各解释器、观察工作区和已返回结果内存。超过四个同时调用仍同步等待可用槽位，不丢帧。

上述数量仅计算独立池；如另行预启动有序模式的父线池，还需计入该池资源。

`processing_mode` 和空闲切换接口不变。恢复有序模式时收齐在途调用，可先使用 `core.start_observers(processing_mode="ordered", frame_shape=..., occlusion_dtype=...)` 准备相应资源，再调用 `processor.set_processing_mode("ordered", first_input_seq=...)`。两种模式继续共享单帧算法。

加速 worker 固定使用创建时的构造配置；运行中修改普通算法参数时，应先收齐在途调用，再关闭并重建实例。现有模式切换与 `freeze_widths()` 显式接口仍可正常使用。

## 原生构建与复现

原生代码不在推理中编译，DLL/平台二进制不提交仓库。使用本机 GCC/Clang 兼容编译器显式构建：

```text
python scripts/development/build_native_lsd.py --compiler <compiler-path> --native-cpu
python scripts/development/run_native_tests.py
```

`--native-cpu` 保留 `-fno-fast-math -ffp-contract=off`，生成本机 CPU 优化二进制，不应复制到不同 CPU 的主机。普通可移植构建可省略该参数；TCC 保留兼容构建但不支持该优化参数，性能不等同于优化编译器。本机使用官方便携 Zig 的 `zig cc`（Clang），只在工作目录缓存编译资源，没有安装或修改调用方 PATH、GC、OpenCV、BLAS 或系统电源设置。私有观察进程沿用其独立 OpenCV 单线程配置。

评测使用 `scripts/benchmarks/benchmark_independent_latency.py`：先逐帧独占调用，再让四个外部调用线程同时进入同步接口。`--prepare-inputs` 只传形状和 dtype 准备资源；`--reference-records` 按数据集、任务序号、完整输入 SHA 和输出数组记录核对基线。原始七图及派生序列为裁剪上下文，1080p 单/双线连续帧为已知标定的合成视野；测量不代表所有真实直播场况。

## 正式同轮对照

本机 i9-14900KF、Windows、Python 3.12.14、NumPy 2.5.2、OpenCV 5.0.0，CPU 推理，1080p 和 uint8 遮挡图。基线使用保存的原 TCC 二进制，新版使用上述 Clang 本机优化构建；收益包含编译、原生内核和执行架构改进，不全部归因于 LSD 算法。NVIDIA GPU 不参与本表计算。

单线、双线分别使用 180 帧、已知标定的连续合成视野。以下正式数字取当前源码的 `optimized_verified`、`stress_verified` 重验批次。表中为完整同步 API 的墙钟延迟，含输入/输出复制、内部通信和资源等待。所有首帧、切镜、慢帧均保留。

| 场景 | 基线均值 / P95 ms | 优化均值 / P95 ms | 优化最大 ms | 优化 <10 ms |
|---|---:|---:|---:|---:|
| 单线，逐帧独占 | 7.627 / 8.427 | 7.461 / 8.070 | 8.846 | 180/180 |
| 双线，逐帧独占 | 8.939 / 9.656 | 8.214 / 8.853 | 9.582 | 180/180 |
| 单线，四调用突发 | 20.469 / 23.099 | 8.312 / 9.287 | 13.756 | 173/180 |
| 双线，四调用突发 | 21.182 / 31.872 | 9.095 / 9.825 | 10.839 | 173/180 |

本轮长序列达到单/双线 P95 <10 ms，尚未达到所有并发调用均 <10 ms。单线少量返回阶段暂停仍可超过 10 ms，不能将 worker 核心时间当作调用耗时来隐藏它。

当前原七图对照批次还包含每种视野各 24 帧的短序列；其独占 P95 为 8.957 / 9.322 ms，并发 P95 为 9.052 / **10.104205 ms**，分别 24/24、21/24 帧 <10 ms。双线短序列仍超过 10 ms，保留该结果，不用长测数字替换，也不声称已有硬实时保证。

此前同业务标准路径、早于当前源码重验的 24 帧双线测量，P95 为 **10.007410 ms**，22/24 帧 <10 ms；仅作为先前临界证据保留其[原报告](../outputs/independent_10ms_release/optimized_final/synthetic_1920x1080_two_line/report.json)和[逐帧记录](../outputs/independent_10ms_release/optimized_final/synthetic_1920x1080_two_line/frames.jsonl)。这不是当前源码的正式测量，也不替换上面的 10.104205 ms。

效果核对覆盖原 7 图、168 帧照片派生、48 帧短序列和 360 帧长序列，共 583 个输入。优化前后分别做独占和并发调用，共 2332 次调用，均无丢帧或失败。逐帧完整输出记录中的几何、状态、bbox、数组 shape/dtype/SHA 相同，包括 `protection_alpha` 和 `raw_protection_alpha`；40 组精选参考广告合成 JPG 逐对核对 SHA 相同。本次改动保持原分割、保护范围和逐帧抖动表现，没有将性能优化当作草皮破损分割质量改进。

## 阶段明细

以下为上述 180 帧长测的四调用突发均值，单位 ms。第一张表是完整调用的分区；最后一行包含接口封装与未单列的小开销。各项独立四舍五入，合计使用未舍入值。槽位等待包含入口锁及调度等待，本次真正等待可用槽位的容量等待为零。

| 调用端阶段 | 单线 | 双线 |
|---|---:|---:|
| 槽位入口等待 | 0.317 | 0.234 |
| 输入验证 | 0.005 | 0.012 |
| 输入复制 | 0.669 | 0.758 |
| 请求发送 | 0.148 | 0.135 |
| worker 往返，包含内部处理 | 7.046 | 7.765 |
| 返回数组复制 | 0.092 | 0.153 |
| 接口及其他 | 0.035 | 0.037 |
| **完整同步调用** | **8.312** | **9.095** |

入口等待中，锁等待均值为 0.295 / 0.207 ms，容量等待均为 0；这些是上表第一行的子集，不能再相加。相较之下，原双线版单个父线观察池的显式等待均值为 **11.398 ms**，原单线虽没有池等待，其观察墙钟仍达到 **15.672 ms**，不能将全部耗时解释为单帧计算。

worker 往返内部的核心处理进一步拆分如下，属于上表的嵌套分解；仍为墙钟时间，观察阶段包含内部检测进程通信。

| worker 内部阶段 | 单线 | 双线 |
|---|---:|---:|
| 验证与独立线宽档案 | 0.075 | 0.070 |
| 标定投影与 ROI 几何 | 0.524 | 0.555 |
| 共享预处理准备 | 0.004 | 0.004 |
| 白线观察，扣显式资源锁等待 | 5.533 | 5.975 |
| 观察资源锁等待 | 0 | 0.001 |
| 位置/方向修正 | 0.072 | 0.176 |
| 两张 protection alpha 栅格化 | 0.210 | 0.327 |
| 其他几何与结果构造 | 0.134 | 0.218 |
| **worker 核心分区合计** | **6.551** | **7.325** |

往返还包括 worker 输出共享复制（均值 0.024 / 0.031 ms）、请求到 worker 的队列/调度间隔及结果返回。worker-ready 到 caller-receive 均值为 0.431 / 0.364 ms，含序列化、调度、运行时暂停等，不能称作纯网络 IPC 或纯 CPU。

观察器子计时如下。双线列将两个父线任务的对应耗时相加，两个任务实际并行，**不能相加成整帧耗时，也不能与上述 worker 合计再次累加**。原生路径的 `sampling` 主要记录 tile 取样；`native_evidence` 记录归一化、C 证据和 OpenCV 回调，已经扣除 LSD，是不同的区段。候选去重、部分对象构造等开销包含在观察总时长中，因此这些子计时仍不是观察总时长的完整分区。

| 父线任务子计时 | 单线 | 双线任务之和 |
|---|---:|---:|
| LSD | 2.869 | 4.293 |
| sampling | 1.060 | 1.865 |
| native_evidence（归一化、证据与回调） | 0.934 | 1.536 |
| 鲁棒加权 SVD | 0.295 | 0.571 |
| 可选协方差 | 0 | 0 |

独占调用均值为 7.461 / 8.214 ms；其中 worker 内部观察均值 5.474 / 5.781 ms。并发变慢仍包含缓存、调度和运行时影响，不能直接用两者相减得到精确的 CPU/GIL 等待。

上述 1080p 长测在比赛前显式资源启动及 metadata-only 准备的完整墙钟为约 **0.430–0.455 秒**，其中共享缓冲准备约 70–73 ms。此成本没有放入逐帧平均值；尚未执行预启动的首次调用及后续分辨率/dtype 变更会实际承担相应成本。物理线宽预热也属于比赛前单列流程。

## 返回长尾诊断

另做一次独立的单线 180 帧观察诊断，使用 `gc.callbacks` 只记录自动收集事件，不调用 collect/disable/freeze、不调整阈值。三个约 14 ms 的并发调用（序号 29、30、31）均与同一次 **generation 2 GC、5.8821 ms** 完整重叠；重叠全部位于 worker-ready 到 caller-receive 时间窗内，其 worker 核心仅为 6.279 / 6.615 / 6.569 ms。诊断前后 GC 仍启用，阈值保持 `[700,10,10]`。

这次诊断捕获了返回长尾与调用端自动 GC 明确重叠的证据；不能据此追认未安装观察回调的正式运行中，每个长尾也是同一原因。诊断记录不替换正式结果，也不并入 583 输入的正式统计。没有为了跑分修改调用者全局 GC 设置。

## 复现与已发布证据

新旧运行使用相同的 benchmark driver、生成器和参考合成代码。导出完整基线后只复制新的 driver 进入快照，保持基线库原字节，再使用各自保存的原生构建。两边均先资源预启动，再从首个直播调用开始计时，没有额外图像 priming 或删除 outlier。固定线宽预热 18 帧、帧率 30、种子 20261030；外部标定和运动直接提供。

```text
python scripts/benchmarks/benchmark_independent_latency.py --output outputs/my_independent_check --backend native --observer-workers 2 --observer-execution process --derived --review --prepare-inputs --core-options-json '{"independent_workers":4,"raster_backend":"native","observer_options":{"backend":"native","compute_uncertainty":false}}'
```

示例将完整 JSON 放在单引号内，适用于 PowerShell 和 POSIX shell。长测另外指定 `--suites synthetic --live-frames 180`；基线在导出的 `bffc10c` 快照运行，使用 `--observer-workers 3`，不传新版 constructor options 或 `--prepare-inputs`。`--reference-records` 指向对应基线结果目录。审核脚本验证完整逐帧记录、双方 source-start/end、同 driver、构建 SHA 和预览 JPG，拒绝覆盖已有审核。

- [七图、168 派生帧与 48 短序列并排审核](../outputs/independent_10ms_release/comparison_verified/index.html)、[审核 JSON](../outputs/independent_10ms_release/comparison_verified/audit.json)。
- [360 帧单/双线长测并排审核与全部分项](../outputs/independent_10ms_release/stress_comparison_verified/index.html)、[审核 JSON](../outputs/independent_10ms_release/stress_comparison_verified/audit.json)。
- [基线源码快照 SHA 清单](../outputs/independent_10ms_baseline_manifest.json)、[新版原生构建记录](../outputs/independent_10ms_release/native_build.json)、[便携编译器下载校验](../outputs/toolchains/zig-x86_64-windows-0.17.0.verified.json)。平台二进制与工具链不提交仓库。
- [579 项原生预加载回归测试，34.685 秒通过](../outputs/independent_10ms_unit_tests.txt)、[wheel 构建日志](../outputs/independent_10ms_release_wheel_build.txt)、[仓库外解包导入与原生缺失回退检查](../outputs/independent_10ms_release/wheel_import.json)。wheel 含原生 C 源和新模块，不含本机 DLL。
- [最终发布来源核验](../outputs/independent_10ms_release/release_source_checks.json)：复核 298 份基线源码、202 份当前执行源及双方重验 source-start/end，并绑定原生构建、579 项测试日志和最终 wheel 导入检查的 SHA。
- [GC 观察诊断与完整事件](../outputs/independent_10ms_gc_diagnostic/gc_observation.json)、[只观察的包装脚本](../outputs/diagnose_independent_gc.py)、[额外诊断运行](../outputs/independent_10ms_gc_diagnostic/report.json)、[诊断启动记录](../outputs/independent_10ms_gc_diagnostic/execution_start.json)、[诊断数据集](../outputs/independent_10ms_gc_diagnostic/synthetic_1920x1080_one_line/report.json)、[诊断逐帧记录](../outputs/independent_10ms_gc_diagnostic/synthetic_1920x1080_one_line/frames.jsonl)。

完整正式 JSON/JSONL 记录如下，JSON 内部路径不作为发布文件存在的保证；此表列出的文件及审核页使用的 JPG 均已纳入发布集合。

| 批次 | 汇总 / 启动 | 数据集报告 / 完整逐帧记录 |
|---|---|---|
| 基线 223 | [汇总](../outputs/independent_10ms_release/baseline/report.json) / [启动](../outputs/independent_10ms_release/baseline/execution_start.json) | [七图](../outputs/independent_10ms_release/baseline/seven_static/report.json) / [逐帧](../outputs/independent_10ms_release/baseline/seven_static/frames.jsonl)；[派生](../outputs/independent_10ms_release/baseline/seven_derived/report.json) / [逐帧](../outputs/independent_10ms_release/baseline/seven_derived/frames.jsonl)；[单线](../outputs/independent_10ms_release/baseline/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_10ms_release/baseline/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_10ms_release/baseline/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_10ms_release/baseline/synthetic_1920x1080_two_line/frames.jsonl) |
| 优化 223 | [汇总](../outputs/independent_10ms_release/optimized_verified/report.json) / [启动](../outputs/independent_10ms_release/optimized_verified/execution_start.json) | [七图](../outputs/independent_10ms_release/optimized_verified/seven_static/report.json) / [逐帧](../outputs/independent_10ms_release/optimized_verified/seven_static/frames.jsonl)；[派生](../outputs/independent_10ms_release/optimized_verified/seven_derived/report.json) / [逐帧](../outputs/independent_10ms_release/optimized_verified/seven_derived/frames.jsonl)；[单线](../outputs/independent_10ms_release/optimized_verified/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_10ms_release/optimized_verified/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_10ms_release/optimized_verified/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_10ms_release/optimized_verified/synthetic_1920x1080_two_line/frames.jsonl) |
| 基线 360 | [汇总](../outputs/independent_10ms_release/stress_baseline/report.json) / [启动](../outputs/independent_10ms_release/stress_baseline/execution_start.json) | [单线](../outputs/independent_10ms_release/stress_baseline/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_10ms_release/stress_baseline/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_10ms_release/stress_baseline/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_10ms_release/stress_baseline/synthetic_1920x1080_two_line/frames.jsonl) |
| 优化 360 | [汇总](../outputs/independent_10ms_release/stress_verified/report.json) / [启动](../outputs/independent_10ms_release/stress_verified/execution_start.json) | [单线](../outputs/independent_10ms_release/stress_verified/synthetic_1920x1080_one_line/report.json) / [逐帧](../outputs/independent_10ms_release/stress_verified/synthetic_1920x1080_one_line/frames.jsonl)；[双线](../outputs/independent_10ms_release/stress_verified/synthetic_1920x1080_two_line/report.json) / [逐帧](../outputs/independent_10ms_release/stress_verified/synthetic_1920x1080_two_line/frames.jsonl) |
