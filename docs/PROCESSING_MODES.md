# 有序平滑与独立逐帧模式

当前 `FullLineSegmenter` 默认采用 strict 几何保护，外边距/外羽化/端点延长为零；独立模式新增以本帧投影为锚、连续置信加权的有限刚性修正，默认上限受 4px 和可见子段宽度两倍共同约束，小修正保留原幅，上限附近平滑饱和。有序位置 EMA/adaptive 保持原逻辑。参数、旧版兼容和限制见 [STRICT_PROTECTION_BAND.md](STRICT_PROTECTION_BAND.md)。本页后续历史性能数字仍属于其记录的旧默认策略，不能代替新策略测量。

当前机器上独立模式的实时观察配置推荐为显式 `observer_workers=3`，依据单/双线两轮同输入对照及既有三线测量，见[观察进程数量对照](OBSERVER_WORKER_COMPARISON.md)。本页保留当时的两模式结果；该观察进程对照当时没有重测 ordered 排序等待，也没有修改当时的 API 或构造默认值。

后续新增块组观察、按可见父线数量的 `auto` 调度及可选精简诊断，仍保持同步 API 和两种处理模式。最新同输入对照与接入参数见[块组与诊断说明](TILE_GROUPS.md)，本页原版本计时保留为历史基线。

独立模式的单帧计算、四调用并发等待、常驻帧进程加速和最新同输入对照见[独立模式耗时说明](INDEPENDENT_LATENCY.md)。本页原 `independent-frames-v1` 的计时作为历史基线保留。

同一套接口通过 `processing_mode="ordered"` 或 `"independent"` 选择处理方式，默认保持 `ordered`。投影、分块观察、鲁棒加权 SVD、观测门控、父线到目标子段的修正、固定物理线宽投影和 alpha 栅格化均共享实现。既有版本保留为 `synchronous-ordering-v1`。

| 行为 | `ordered` | `independent` |
|---|---|---|
| 对外调用 | 同步，每个线程返回自己的帧 | 同步，每个线程返回自己的帧 |
| 源顺序 | 按连续 `input_seq` 等待和执行 | 不等待源顺序，可乱序、跳号、重复时间戳 |
| 位置和方向 | 运动对齐历史后 EMA/配置的跟踪器融合 | 本帧观察连续置信加权并有限修正本帧投影，无历史融合 |
| 弱观测 | 有条件短时保持历史，再向投影回退 | 使用本帧投影回退 |
| 宽度 | 预热冻结的物理宽度按本帧相机投影 | 相同 |
| 上一帧运动、投影、观测时间、协方差 | 读取并在成功后提交 | 不读取、不提交 |
| 切镜 | 按源顺序重置位姿历史 | 各帧独立，不需要跨帧切镜状态 |

独立模式保留投影附近的 LSD 采样、图像证据和稳健拟合，当前默认对置信度使用 smoothstep(0.15,0.6)，上限 75% 内保留原始几何修正幅度，只在更大的修正处使用连续 tanh 饱和尾部。默认 `independent_correction_px=4`、`independent_correction_width_ratio=2`，约束的是整个有限子段足迹相对本帧投影的位移，不是跨帧速度。`0` 使用纯投影位置，`None` 回到旧独立修正；两种设置都不创建历史。它不通过每帧创建完整核心、清空共享历史或假装切镜实现，也不保证输入标定抖动被消除。

## 接入与切换

准备核心的线宽档案和观察资源后，使用同一同步封装：

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter

core = FullLineSegmenter(
    width_profile=profile,
    estimate_motion=False,
    observer_workers=3,
    observer_execution="process",
    observer_options={"backend": "native"},
)
core.start_observers()

processor = SynchronousOrderedSegmenter(
    core,
    processing_mode="ordered",  # 改成 "independent" 即可选择逐帧模式
    first_input_seq=0,
)

result = processor.process(
    image, frame_id, timestamp_ms,
    input_seq=input_seq, shot_seq=shot_seq,
    world_to_image=H,
    motion_h=motion_h,
    motion_from_input_seq=previous_input_seq,
    occlusion_mask=occlusion_mask,
)

# 先等待业务中所有在途调用返回，再切换；不需要重新预热线宽。
processor.set_processing_mode("independent")
result = processor.process(image, frame_id, timestamp_ms, world_to_image=H)

# 返回有序模式必须明确下一张提交任务的源序号，不能从首到帧猜测。
processor.set_processing_mode("ordered", first_input_seq=next_input_seq)
# 随后恢复传入 input_seq、shot_seq 和正确的运动参考。

# 收齐调用结果后释放资源。
processor.close()
```

封装的 `process_projected()` 同样通过构造参数和 `set_processing_mode()` 选择模式，可继续接受现有像素端点/宽度，不强制要求世界线宽档案。封装不接受逐次调用的模式覆盖；单次覆盖仅由下文的底层核心支持。Windows 观察进程的创建仍须置于业务入口的 `if __name__ == "__main__":` 保护中。

`set_processing_mode(processing_mode, *, first_input_seq=None)` 只在全部调用退出且没有已登记等待任务时执行，否则明确报错，不自动丢弃或跳过任务。恢复有序模式时重建排序水位，第一帧强制清除旧位姿历史；冻结线宽和已预启动资源保留。已关闭或中止的实例不能通过切换模式复活。模式不是可在同时到达的不同帧上任意交错修改的设置。

独立模式可省略 `input_seq`、`shot_seq`、`motion_from_input_seq`；提供时仍校验基本类型，但不据其排序或检查前后引用。有效 `motion_h` 不参与独立结果，非法矩阵仍报错。本帧图像、标定、端点和遮挡缓冲在整个同步调用期间保持不变，输出仍为现有 `ProtectedFrameResult`，按本帧身份匹配合成。

有序模式的 `max_reorder`、`max_in_flight` 和排序等待超时只用于有序路径。独立模式不建立该准入队列，外部系统需要限制并发调用线程和输入缓冲总量；它不会通过超时跳过某帧。

## 核心复用与并发

`FullLineSegmenter` 本身也提供相同的构造参数，以及 `process(..., processing_mode=None)` / `process_projected(..., processing_mode=None)` 单次覆盖；`None` 继承构造配置。此底层接口不会替调用方排序。有序调用仍需由外部串行化，推荐统一经同步封装进入，不混用封装与底层旁路调用。

独立核心只使用局部帧状态，成功和失败均不会改变原有有序跟踪历史；每个调用在自己的线程执行。共享的观察线程池/进程池及工作缓冲由资源锁保护，单线本地观察可并发执行。**没有源顺序等待不等于没有资源等待**：多个双线帧竞争同一观察池时会等待资源，耗时计入核心调用，不能把这部分从延迟中减掉。关闭操作等待现有读者结束后释放资源。

世界标定入口仍需冻结物理线宽；公开数据中的显式名义宽度回退仍不等同于真实场地测宽。宽度的像素变化取决于本帧投影。连续保护条带对缺漆处的原草地保留行为不变，本轮没有消除已有草地槽问题。

## 诊断与验证

结果顶层诊断记录 `processing_mode`；独立模式记录无历史使用和忽略外部运动的原因。`diagnostics["ordering"]` 保留调用身份、线程和计时；独立模式 `ordering_wait_ms=0`，入口检查/锁开销另有记录，完整调用延迟仍包含它们。核心 `timings_ms["observer_resource_wait"]` 记录共享观察资源等待，并包含在核心总耗时中。

旧 `independent-frames-v1` 发布时，独立数值参考是相同配置的有序核心逐帧 `force_cut=True`、无运动的结果。当前独立默认有额外有限修正，两种模式首帧的位置结果允许不同，不能沿用该旧等价声明。测试仍检查乱序、并发、输入/输出所有权、宽度保持、历史不变、失败路径、模式边界和关闭生命周期；新的几何支撑与校正上限另有测试。历史有序兼容性记录与 `synchronous-ordering-v1` 比较，原始报告保持不变。

评测复用现有脚本，两种模式使用相同输入、相同原生内核和显式固定宽度：

```text
python -m unittest discover -s tests -t . -v
python scripts/benchmarks/benchmark_synchronous_ordering.py --backend native --processing-mode ordered --output outputs/processing_modes_ordered
python scripts/benchmarks/benchmark_synchronous_ordering.py --backend native --processing-mode independent --output outputs/processing_modes_independent
```

评测将输入生成、预热、进程预启动和评分写盘放在计算计时外；所有已启动的本帧观察、输入复制、IPC 与资源等待均在核心计时内。四线程突发调用用于验证并发和乱序契约，不能代表真实上游的延迟分布。七图为裁剪上下文，1080p 单/双线视野为现有合成源的图像内变焦，不能当作真实直播标定验证。

## 本轮结果

**484 项回归测试通过（21.326 秒）。** 七张原始 ROI、168 帧七图派生序列和各 24 帧的单/双线 1080p 合成视野，共 223 个输入，两模式各自全部处理成功，零失败、零丢帧。

- 有序模式 223 帧的输入、几何、状态、ROI 边界和所有输出数组与 `synchronous-ordering-v1` 的正式逐帧记录完全一致。
- 独立模式 223 帧的输出与相同算法每帧强制首帧的无历史参考逐字节一致；输出宽度与有序模式完全相同，排序等待均为 0。
- 独立核心最多同时进入四个调用；每个结果仍由自己的原调用线程同步返回，进程工作缓冲及诊断没有串帧。

| 输入 | 有序核心 P95 ms | 独立核心 P95 ms | 有序完整调用 P95 ms | 独立完整调用 P95 ms |
|---|---:|---:|---:|---:|
| 七张原始 ROI | 7.74 | 15.45 | 25.66 | 15.46 |
| 七图派生序列 | 7.91 | 16.43 | 25.39 | 16.45 |
| 1080p 合成单线 | 7.59 | 21.25 | 31.36 | 21.27 |
| 1080p 合成双线 | 9.67 | 30.30 | 38.45 | 30.32 |

以上是同机四线程突发到达的墙钟结果。独立模式的核心耗时包含重叠调用产生的 CPU/Python 调度竞争，双线还包含共享观察池资源等待：双线资源等待平均 9.73 ms、P95 21.22 ms，是核心观察耗时的子项，不能再相加。单线没有该观察池锁等待，但仍存在并发计算竞争。因此本轮不能宣称独立并发调用达到 P95 <10 ms；没有源顺序等待不代表每调用延迟只等于原单路核心耗时。

运动对齐后，七图派生序列的相邻法向端点变化平均值由有序的 **0.084 px** 增至独立的 **0.779 px**，P95 由 **0.285 px** 增至 **3.082 px**；平均方向变化由 **0.0086°** 增至 **0.0421°**。这是相邻结果的变化，不是对独立真值的位置误差。七图无像素真值，合成视野也不能替代真实直播验证；保留有序模式作为默认值。

产物：

- [两模式合成与 alpha 并排查看](../outputs/processing_modes_release/index.html)、[兼容性/稳定性审计](../outputs/processing_modes_release/audit.json)、[完整测试日志](../outputs/processing_modes_unit_tests.txt)。合成图使用相同的全覆盖参考颜色广告，遮挡前景取并集；它不是生产广告版位，评分和合成均在推理计时外。
- 有序：[总报告](../outputs/processing_modes_release/ordered/report.json)；七图[报告](../outputs/processing_modes_release/ordered/seven_static/report.json)/[逐帧](../outputs/processing_modes_release/ordered/seven_static/frames.jsonl)，派生[报告](../outputs/processing_modes_release/ordered/seven_derived/report.json)/[逐帧](../outputs/processing_modes_release/ordered/seven_derived/frames.jsonl)，单线[报告](../outputs/processing_modes_release/ordered/synthetic_1920x1080_one_line/report.json)/[逐帧](../outputs/processing_modes_release/ordered/synthetic_1920x1080_one_line/frames.jsonl)，双线[报告](../outputs/processing_modes_release/ordered/synthetic_1920x1080_two_line/report.json)/[逐帧](../outputs/processing_modes_release/ordered/synthetic_1920x1080_two_line/frames.jsonl)。
- 独立：[总报告](../outputs/processing_modes_release/independent/report.json)；七图[报告](../outputs/processing_modes_release/independent/seven_static/report.json)/[逐帧](../outputs/processing_modes_release/independent/seven_static/frames.jsonl)，派生[报告](../outputs/processing_modes_release/independent/seven_derived/report.json)/[逐帧](../outputs/processing_modes_release/independent/seven_derived/frames.jsonl)，单线[报告](../outputs/processing_modes_release/independent/synthetic_1920x1080_one_line/report.json)/[逐帧](../outputs/processing_modes_release/independent/synthetic_1920x1080_one_line/frames.jsonl)，双线[报告](../outputs/processing_modes_release/independent/synthetic_1920x1080_two_line/report.json)/[逐帧](../outputs/processing_modes_release/independent/synthetic_1920x1080_two_line/frames.jsonl)。

审计复现：

```text
python scripts/audits/audit_processing_modes.py --ordered outputs/processing_modes_release/ordered --independent outputs/processing_modes_release/independent --output outputs/processing_modes_release
```

正式两模式评测还传入 `--live-frames 24 --review`，生成稀疏合成图；脚本在前后记录源码和原生二进制指纹。审计同时校验三份总报告、全部数据集报告和逐帧日志的 SHA，参考历史产物不覆盖。
