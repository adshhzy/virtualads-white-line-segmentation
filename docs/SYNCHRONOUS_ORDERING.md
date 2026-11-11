# 多线程同步调用与三帧内无丢帧重排

独立逐帧模式的并发加速与最新单线、双线计时见[独立模式耗时说明](INDEPENDENT_LATENCY.md)。下文继续说明有序模式。

本页说明 `processing_mode="ordered"` 的排序契约及 `synchronous-ordering-v1` 历史测量。当前版本新增不等待源顺序的 `processing_mode="independent"`，默认行为保持有序；统一参数、空闲切换和新对照见[双模式说明](PROCESSING_MODES.md)。

业务允许多个前置线程同时调用，每个线程阻塞等待本帧结果；每张提交的主镜头帧都必须处理。新增 `SynchronousOrderedSegmenter` 在现有 `FullLineSegmenter` 外恢复源顺序，不修改白线观察、拟合、线宽或平滑算法。现有同步核心及 `module-10ms-v1` 标签保留。

封装没有后台调度线程、Future 或回调。每个调用线程登记自己的任务，等待轮到该任务后，在自己的线程中执行核心并返回自己的结果；同一核心最多有一个帧调用在执行。核心内部原有的父线观察进程仍可使用。

## 输入编号

调用方必须在前置处理发生乱序之前确定：

| 字段 | 含义 |
|---|---|
| `input_seq` | 所有会提交给本实例的主镜头任务的连续序号，跨切镜继续递增 |
| `shot_seq` | 按源视频顺序生成的镜头序号，在处理顺序上不能倒退 |
| `frame_id` | 原视频帧身份，仍传给白线核心，不必等于 `input_seq` |
| `timestamp_ms` | 原视频真实 PTS，重排等待不能改变它 |
| `motion_from_input_seq` | 提供 `motion_h` 时，它所参考的上一次成功处理任务序号 |

`first_input_seq` 必须在构造时明确指定，不能用第一张到达帧猜起点。例：期望 100，收到 103 时应等待 100，而不是把 103 当第一帧。

非主镜头不传入图像，也不占用本封装的 `input_seq`。如果前置系统只有含跳号的全局帧号，需要增加连续任务编号，或在接入层明确登记跳过区间；现有封装不会猜测某个缺口是非主镜头还是迟到帧。

## 同步调用

使用世界标定入口 `process()` 前，先完成原有核心的线宽预热/冻结，或装载已有 `width_profile`。以下函数由业务的多个前置线程同步调用：

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter


def create_processor(profile):
    core = FullLineSegmenter(
        width_profile=profile,
        estimate_motion=False,
        observer_workers=3,
        observer_execution="process",
        observer_options={"backend": "native"},
    )
    core.start_observers()  # 可在比赛预热期执行，无图像处理
    return SynchronousOrderedSegmenter(
        core,
        first_input_seq=0,
        max_reorder=3,
        max_in_flight=5,
        wait_timeout_s=None,
        close_core=True,
    )


def process_prepared_frame(ordered, packet):
    return ordered.process(
        packet["image"], packet["frame_id"], packet["timestamp_ms"],
        input_seq=packet["input_seq"],
        shot_seq=packet["shot_seq"],
        motion_from_input_seq=packet.get("motion_from_input_seq"),
        world_to_image=packet["world_to_image"],
        parent_segments_world=packet.get("parent_segments_world"),
        segments_world=packet.get("segments_world"),
        motion_h=packet.get("motion_h"),
        occlusion_mask=packet.get("occlusion_mask"),
        scene_id=packet["scene_id"],
        force_cut=packet.get("force_cut", False),
    )  # 返回本帧 ProtectedFrameResult，不返回 Future
```

同样支持 `ordered.process_projected(...)`；其 `priors`、`parent_priors` 等参数与原入口一致，仍可直接使用调用方提供的像素端点/宽度，不强制要求物理线宽档案。每个视频流一个封装实例。所有直播调用都经过封装，不要同时直接调用其底层核心；所需的预热、冻结、观察进程预启动应先完成。Windows 的进程创建仍需放在 `if __name__ == "__main__":` 保护的业务入口中。

图像、遮挡图、标定及端点数组均为借用输入，在整个阻塞调用返回前保持内容不变；封装不复制全图。结果仍为原来的局部 ROI alpha 和几何，额外增加 `result.diagnostics["ordering"]`。核心状态提交按源顺序执行，但操作系统可能影响不同调用线程拿到返回值后的消费顺序；下游必须继续按帧身份匹配图像与结果。

## 窗口、容量与前置线程

`max_reorder=3` 表示缺少某个源序号时，最多允许其后三个序号提前进入。例如期望 100，可先收到 101、102、103；104 在缺口未被接收前到达会明确报错。正常按序到达的处理积压另行计算，不会被误判为乱序超界。

封装分别维护接收缺口和处理进度。默认最多五个已获准任务，兼顾当前执行帧、提前帧和最早缺失帧的预留位置；后来的调用等待准入。缺失的最早帧不会因为许可被未来帧占满而无法进入。

`max_in_flight` 约束已获准任务，不代表整个外部系统只持有这些图像：尚未获准的调用线程仍持有自己的输入缓冲。前置系统应限制并发任务及缓冲总量。

**外部必须保证缺失早帧仍有机会进入。** 如果所有前置线程都阻塞在较晚的同步调用上，而早帧还在它们的上游队列中，模块无法启动那个任务。应按源顺序分派前置任务、保证最早任务已在运行，或给早帧保留交付能力；四个独立调用线程可覆盖包含最早帧的四帧重排组，不能把四个线程都安排给更晚任务。

## 切镜、运动与故障

- 新镜头帧提前到达时只登记，不提前重置旧镜头。轮到该源序号执行时，`shot_seq` 或 `scene_id` 改变会触发 `force_cut=True`，并清除跨镜头 `motion_h`。物理线宽保留。
- 同镜头提供 `motion_h` 时，`motion_from_input_seq` 必须等于最后成功处理的序号；错误引用在核心调用前报错。省略运动矩阵时，保留原核心的标定回退/图像运动配置。
- 重复序号、已提交旧序号及超出重排窗口的请求明确报错，不悄悄覆盖缓存或丢弃任务。
- 某帧核心校验或处理失败时，不推进处理序号；该调用收到原异常，后续调用继续等待。上游可修正后补交相同 `input_seq`，成功后恢复。镜头和运动引用校验同样在核心调用前完成。
- 默认不设置等待时限，因为三帧的序号范围不能给出严格的墙钟等待上限。设置 `wait_timeout_s` 后，等待超时会停止本流并让等待调用显式失败，不会自动跳过缺帧。已经执行中的核心调用仍安全完成并返回本帧结果。
- `abort(reason)` 可唤醒等待者并停止后续提交；`close()` 同样唤醒等待者，等待当前核心调用结束，再按 `close_core` 配置释放核心资源。正常结束应先收齐全部调用结果再关闭；缺帧或前置失败时应补交或显式停止，不能期待关闭操作代为处理未到达的图像。

`snapshot()` / `statistics` 提供待处理序号、接收缺口、活动序号、已获准数和计数器，不保留过去的图像、结果或异常 traceback。

## 计时与验证

`diagnostics["ordering"]` 包含：

| 字段 | 含义 |
|---|---|
| `input_seq` / `shot_seq` | 本调用的源身份 |
| `admission_wait_ms` | 入口检查、锁/登记及等待准入的累计时间，不是纯容量等待 |
| `ordering_wait_ms` | 获准后等待自己的顺序及独占核心的时间 |
| `compute_ms` | 原白线核心同步调用耗时 |
| `total_ms` | 截至返回诊断构造前的累计时间，外部完整调用还包括最后的清理/返回开销 |
| `execution_thread_id` | 实际执行核心的调用线程身份 |

计时不会改写源视频 PTS。此前约 8.33 ms 的指标是[指定三目标配置的核心计算](TEN_MS_MODULE.md)，不能包含本次重排等待。稳定输入节奏下三个帧周期约为 30 fps 的 100 ms 或 25 fps 的 120 ms，但前置处理停顿会使等待更长；每次调用的总阻塞延迟必须单独统计。

本轮以当前核心的有序调用作参考，外部四个调用线程模拟三帧以内乱序。七张原图、168 帧七图派生序列，以及各 24 帧的单线/双线 1080p 合成视野，共 **223 帧全部成功处理、零丢帧、223 次输出逐字节一致**，几何与 alpha 最大差值均为 0。每个调用在自己的线程中执行本帧，核心的最大同时调用数为 1。

| 输入 | 帧数 | 有序参考核心平均 / P95 ms | 乱序封装核心平均 / P95 ms | 顺序等待平均 / P95 ms | 完整同步调用平均 / P95 ms |
|---|---:|---:|---:|---:|---:|
| 七张原始 ROI | 7 | 5.76 / 7.36 | 5.70 / 7.53 | 6.66 / 19.02 | 12.38 / 24.88 |
| 七图派生 | 168 | 5.29 / 7.73 | 5.41 / 7.96 | 8.51 / 20.10 | 13.94 / 26.78 |
| 1080p 单线视野 | 24 | 7.44 / 7.89 | 7.28 / 7.93 | 10.39 / 24.29 | 17.70 / 31.36 |
| 1080p 双线视野 | 24 | 9.42 / 9.79 | 9.14 / 9.54 | 12.86 / 28.98 | 22.03 / 37.71 |

表中各自分位数不能相加。完整同步调用从该调用线程实际进入接口开始，到返回本帧结果为止，包含登记、准入、顺序等待、核心计算和返回清理。核心首帧及切镜帧没有删除，双线核心最慢 15.93 ms。观察进程预启动、输入生成和评分写盘均在对应计算计时外。

这些数据证明同步、逐帧保留和时序状态正确，不证明完整阻塞调用低于 10 ms：本轮核心计算的 P95 低于 10 ms，重排等待会额外增加延迟。测试驱动每次最多持有四个源输入包，以受控完成顺序触发乱序，没有复用预计算分割结果。不同视野、机器和前置处理完成节奏会有不同耗时。

**469 项完整回归测试通过（20.814 秒）**，包含四帧全部 24 种到达排列、最早帧预留许可、普通有序积压、每调用返回自身对象/线程、核心失败后同序号重试、跨切镜重排、运动参考错误、等待超时、关闭与借用输入释放。封装以外的既有核心源码未修改。

评测代码仅在外部测试驱动中创建调用线程，模块自身没有后台执行线程。测试比较同一算法、独立状态的有序调用与乱序同步调用；所有输入都需恰好处理一次，每个调用只拿到自身帧。模拟到达顺序不能当成真实前置系统的延迟分布。

复现：

```text
python -m unittest discover -s tests -t . -v
python scripts/benchmarks/benchmark_synchronous_ordering.py --backend native --live-frames 24 --output outputs/synchronous_ordering_reproduced
```

没有本机原生构建时，可使用 `--backend python`；原生构建步骤见[模块配置说明](TEN_MS_MODULE.md)。单/双线 1080p 视野是原有合成源的固定图像内变焦/裁剪，图像、投影与运动矩阵同步变换，仍标为合成验证。七图只有裁剪上下文，不能证明完整球场标定或真实直播时延。

- [正式报告](../outputs/synchronous_ordering_release/report.json)、[完整测试日志](../outputs/synchronous_ordering_unit_tests.txt)。
- 七图：[报告](../outputs/synchronous_ordering_release/seven_static/report.json)、[逐帧记录](../outputs/synchronous_ordering_release/seven_static/frames.jsonl)。
- 七图派生：[报告](../outputs/synchronous_ordering_release/seven_derived/report.json)、[逐帧记录](../outputs/synchronous_ordering_release/seven_derived/frames.jsonl)。
- 1080p 单线：[报告](../outputs/synchronous_ordering_release/synthetic_1920x1080_one_line/report.json)、[逐帧记录](../outputs/synchronous_ordering_release/synthetic_1920x1080_one_line/frames.jsonl)。
- 1080p 双线：[报告](../outputs/synchronous_ordering_release/synthetic_1920x1080_two_line/report.json)、[逐帧记录](../outputs/synchronous_ordering_release/synthetic_1920x1080_two_line/frames.jsonl)。
