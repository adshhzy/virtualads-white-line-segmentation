# 白线模块 10 ms 目标：局部预处理、原生采样与父线进程并行

多线程乱序到达、同步返回本帧结果的新增接入层见[同步重排说明](SYNCHRONOUS_ORDERING.md)。本页指标是有序核心调用，接入层的顺序等待须另外计入阻塞延迟。

本轮针对完整白线模块的 **1080p、三个目标、P95 <10 ms** 目标。原图、相机投影、帧间运动和前景遮挡由外部提供；模块输出规定子段的 `protection_alpha`。相机参数估计、广告合成、GPU、编解码和评测写盘不计入。

当前发布标签为 `module-10ms-v1`，基线标签为 `module-10ms-baseline-f4a0dec`，指向原 `block-lsd-v2` 提交 **f4a0deca8f0166309cbb54d5407661744da8f9fb**。通过独立包别名导入不可变源码快照，新旧版本分别持有跟踪状态、共用完整冻结线宽档案。已有冻结目录、旧标签和 `visible_mask` 入口不改写。

正式同轮对比中，三个 1080p 三目标场景共 180 个直播帧，完整模块平均从 **19.80 ms 降至 8.33 ms**，P95 从 **20.99 ms 降至 9.34 ms**，达到本轮 P95 目标。采用三个已预启动的 CPU 工作进程；仍有 4 帧超过 10 ms，最慢 15.13 ms，因此没有达到每帧均低于 10 ms。

## 本轮改动

1. `estimate_motion=False` 时不再生成、缩放和复制不使用的运动缩略图；外部矩阵、切镜、时序开关和标定回退的选择规则保持一致。开启图像运动估计时仍维护所需缩略图。
2. LSD 路径按各块实际需要的源图矩形处理灰度和遮挡，保留双线性插值边界。先转灰度再重采样，维持原来的 uint8 舍入及浮点映射规则。浮点遮挡图的有限值仍在入口校验。
3. 可选 C 内核处理局部归一化及 LSD 边缘后的候选几何、证据筛选和采样调度，像素插值仍调用原来的 OpenCV `remap`。LSD 检测器仍为 OpenCV STD；最终去重、稳健加权 SVD 与时序跟踪的规则保留。特殊输入可回退到 Python，报告记录实际原生块数和回退块数。临时 ctypes 缓冲视图避免循环持有关系，减少不必要的周期回收；保留调用方的 Python GC 和数值设置。
4. 可选三个持久 `spawn` 进程分别观察父线，每条父线固定使用一个工作进程及其独立双向 Pipe。父进程按固定目标顺序接收结果、跟踪并生成 alpha；每帧观察全部完成后才提交状态。直播进程返回拟合几何、置信度及必要诊断，省去父进程不消费的采样数组传输；完整采样、去重和拟合仍然执行，预热线宽采样也完整保留。

分块长度仍为 **160 px**、常规重叠 **24 px**，不通过扩大块长、跳帧、减少父线覆盖或改变阈值来换速度。只有规定子段获得保护，整条父线用于提供位置与方向证据。

默认 `observer_workers=1` 保留串行调用；不会自动创建三个后台进程。`observer_execution="process"` 当前只支持 LSD，`observer_workers` 范围为 1–3。少于两个可观察父线时仍可走本地路径，因此七张裁剪 ROI 的结果不能直接代表三目标并行性能。

## 接入与生命周期

每个有序相机流使用一个 `FullLineSegmenter`，逐帧同步调用。以下是接入骨架；`samples`、冻结线宽档案及结果消费者由业务系统提供：

```python
from white_line.full_line import FullLineSegmenter


def run_match(samples, frozen_width_profile, handle_result):
    with FullLineSegmenter(
        width_profile=frozen_width_profile,
        estimate_motion=False,
        observer_mode="lsd",
        tracking_mode="ema",
        observer_workers=3,
        observer_execution="process",
        observer_options={"backend": "native"},
    ) as segmenter:
        # 可在比赛预热期执行；只启动进程/加载库，不处理图像。
        startup = segmenter.start_observers()
        for sample in samples:
            result = segmenter.process(
                sample["image"], sample["frame_id"], sample["timestamp_ms"],
                world_to_image=sample["world_to_image"],
                motion_h=sample.get("motion_h"),
                occlusion_mask=sample.get("occlusion_mask"),
                scene_id=sample.get("scene_id", "main_camera"),
                force_cut=sample.get("force_cut", False),
            )
            handle_result(result)
        return startup


if __name__ == "__main__":
    # 在此创建业务数据源，并调用 run_match(...)。
    # Windows 的进程模式必须把启动调用放在这个保护分支内。
    pass
```

`world_to_image` 是球场平面到当前帧的投影；`motion_h` 是上一帧到当前帧的图像对齐矩阵，两者含义不同。已有业务也可继续使用 `K/w2c` 或 `process_projected` 的端点输入。线宽在预热阶段估计并冻结，直播继续由相机投影确定。

`start_observers()` 可选。省略时，进程启动发生在第一次需要并行观察的调用内，冷启动耗时应计入该次调用。显式启动时需单独记录启动耗时，不能把预启动后的结果称为包含进程冷启动。启动不会跑伪造帧、预计算观察结果或修改跟踪历史。

使用 `with` 或在最后一帧后调用 `close()`；不要与进行中的 `process()` 并发关闭。同一实例不支持重叠帧调用。输入图像及遮挡存储在同步调用返回前保持不变；输出不会别名共享输入。

## 原生内核构建

C 源码随包保留，平台二进制和本机构建清单位于 ignored 的 `white_line/_native_bin/`，不会作为通用二进制发布。加载时检查源码、二进制 SHA256、ABI 和平台；不自动编译、下载或安装软件。

本轮 wheel 检查确认 C 源码、加载器和进程观察模块按原始字节包含在包中，平台二进制未打入 wheel，见[打包检查](../outputs/ten_ms_final/package_check.json)。

- `backend="python"`：显式使用 Python 证据路径。
- `backend="auto"`：使用通过校验的本机构建，缺少可用构建时回退 Python。
- `backend="native"`：要求存在通过校验的原生构建，否则明确报错；特殊块仍可按已有规则回退 Python，诊断会记录。

在源码仓库根目录，使用已安装依赖的 CPU Python 和已有 C 编译器。Windows 例如：

```text
python scripts/development/build_native_lsd.py --compiler "C:\tools\tcc\tcc.exe"
```

将路径换成实际编译器位置。本机复用了已有环境中的 `E:\dev\virtualAds\env\paste_gpu_performance\Lib\site-packages\triton\runtime\tcc\tcc.exe`，并未安装新依赖。TCC 只用于构建 CPU 内核，不表示白线处理使用 GPU 或 Triton。

POSIX 上已有 `cc`、Clang 或 GCC 时可执行：

```text
python scripts/development/build_native_lsd.py
```

构建脚本记录编译器、命令、源码和二进制 SHA256。重新构建前应关闭持有旧 DLL 的进程，并在新 Python 进程中验证新构建；加载器会缓存已核验的后端选择。

## 测速范围与资源

本机为 Windows 11、Intel Core i9-14900KF（24 核、32 逻辑处理器），本轮不使用 GPU。测试进程的 OpenCV 线程数显式设为 1；三个新建观察子进程各自也使用一个 OpenCV 线程，保持调用方的数值优化标志。库不更改调用方全局线程配置。

进程池使用标准库 `multiprocessing` 的 `spawn`、固定私有 Pipe 和共享内存，最多同时处理一帧、提交三个父线任务，不跨帧排队。图像和可选遮挡各有一份可复用共享缓冲区，所有读者完成后才复用或释放。相同大小输入复用各进程的映射；尺寸、遮挡类型或有无遮挡变化时，先通过每条私有通道确认全部工作进程释放旧映射。故障清理仅终止和回收本实例创建的子进程。

1920×1080 的 uint8 BGR 图像加 uint8 遮挡图需要 **8,294,400 字节**共享输入空间（约 7.91 MiB）。这不包括调用方原图、解释器、各进程局部条带和输出；浮点遮挡图会占用更多空间。实际 `shared_buffer_bytes`、`input_copy_bytes`、工作进程 PID 和任务数量按帧记录。

`wall_ms` 计入完整同步白线调用：校验、投影、局部预处理、共享输入复制、观察进程 IPC、LSD/采样/SVD、跟踪、规定子段 alpha 和结果组装。预启动只在显式指定 `--start-observers` 时排除，逐场景记录在 `profiles[场景].observer_startup` 中。

`process_cpu_ms` 仅是调用方进程及其线程的 CPU 时间，不包含子进程 CPU。父线子计时是各任务耗时之和，不能拿来冒充并行墙钟耗时；阶段墙钟看 `pipeline_ms.block_observation`，复制/IPC/校验等看 `process_observers`。这些子阶段不一定是互斥的完整分解。

评测还排除输入生成、读取/解码、外部相机和运动估计、前景分割、线宽预热/冻结/加载、主进程模块导入及后端指纹检查、广告合成、评分、SHA 校验和写盘。子进程导入/原生库加载是否计入由上述预启动选项决定。没有复用预计算的白线输出。

## 正式结果与效果核对

在上述硬件上使用 `--current-observer-workers 3 --current-observer-execution process --current-lsd-backend native --start-observers`，每个合成场景 18 帧线宽预热和 60 帧直播。下表包含所有 180 个直播帧，首帧及切镜帧均保留：

| 1080p 三目标完整模块 | 基线 | 当前 |
|---|---:|---:|
| 平均 ms/帧 | 19.80 | **8.33** |
| P95 ms/帧 | 20.99 | **9.34** |
| 最慢帧 ms | 21.59 | 15.13 |
| 超过 10 ms 的帧数 | 180 / 180 | 4 / 180 |

平均耗时下降 **57.92%**。三个场景各自的当前平均 / P95 分别为：父线补充 **8.19 / 9.14 ms**、投影抖动 **8.07 / 8.67 ms**、变焦切镜遮挡 **8.74 / 9.43 ms**。每个场景的 P95 均小于 10 ms。

4 个超时帧为三个场景的首个直播帧（frame_id 18，分别为 14.48、14.26、15.13 ms），以及父线补充场景 frame_id 29（10.27 ms）。首帧的共享内存建立、首次观察和其他首次调用成本仍在本次墙钟计时内，没有删除慢帧。

正式测试的 23 个场次/片段会话均显式预启动工作进程，启动平均 **156.03 ms**、最大 **169.90 ms**，单独记录且不计入上述直播耗时。启动仅包含进程创建、导入、子进程本地 OpenCV 设置及原生库加载，没有图像或检测器调用。未预启动的冷进程路径不能引用上述 8.33 / 9.34 ms 作为首次调用耗时。

| 1080p 阶段平均 ms/帧 | 基线 | 当前 |
|---|---:|---:|
| 父线观察阶段墙钟 | 12.34 | 5.71 |
| 入口共享预处理 | 2.28 | 0.004 |
| 外部运动路径维护 | 2.27 | <0.001 |
| 位置/方向跟踪 | 0.48 | 0.53 |
| 保护 alpha 生成 | 1.02 | 1.01 |

入口预处理的局部灰度/遮挡工作转移到了各父线观察阶段，并未消失。当前 5.71 ms 观察墙钟包含平均 **0.41 ms** 共享输入复制，以及 **5.25 ms** 的派发、工作进程计算和返回等待；后者的 `ipc_wall_ms` 不是纯通信成本。540 个父线请求的派发等待平均 0.093 ms、P95 0.183 ms；531 次复用已有输入映射，9 次为各场景各工作进程的首次映射。

每帧平均 **14.27 次 LSD 调用、112,549.73 个条带像素**，优化前后分块、线段和采样点数量一致。180 个直播帧的条带均使用本机原生证据内核，未发生原生回退。

其他输入的同轮结果如下。七图为裁剪 ROI，真实 TS 视频为原生 720p，不能与 1080p 三目标混算：

| 输入 | 直播帧 | 基线平均 / 当前平均 ms | 当前 P95 ms |
|---|---:|---:|---:|
| 七张困难原图 | 7 | 7.06 / 5.76 | 7.71 |
| 七图派生运动序列 | 420 | 6.13 / 5.07 | 7.57 |
| TS 连续广播片段 | 60 | 8.29 / 4.76 | 5.57 |
| TS 公开留出片段 | 80 | 10.65 / 6.53 | 8.51 |

本轮共处理 **987 帧**，其中预热 240 帧、直播 747 帧；126 帧裁剪预热也执行新旧输出比较，因此共 **873 次比较全部逐字节一致**，没有失败帧。最大几何差值和 alpha 差值均为 0，ROI 和状态没有差异；七图参考广告合成全部逐像素相同。运动对齐后的法向位置、宽度及角度变化指标也与基线完全相同，说明这些输入上的分割和抖动保持不变。此次不是分割精度提升。

**452 项回归测试通过，耗时 20.587 秒**，覆盖原生/局部采样等价、外部运动快路径、进程任务顺序、共享内存复用、失败回收和测速边界。本次有限输入达到了 P95 目标，不代表整场所有帧或其他硬件的硬实时保证。

七张困难图只有裁剪上下文，没有完整父线及像素真值；照片派生序列不是实拍视频。公开 TS 片段采用标注投影推导的运动，无法作为独立的标定抖动真值，也缺少遮挡标注。合成序列的生成运动独立于注入的标定误差。固定投影条带仍会保护缺漆处的原草地，性能优化本身不解决已有草地槽问题。

## 复现与正式证据

先单独导出基线，此命令创建源码快照后即退出：

```text
python scripts/benchmarks/benchmark_realtime.py --create-snapshot --baseline-ref module-10ms-baseline-f4a0dec --snapshot outputs/ten_ms_baseline_f4a0dec/source_snapshot --snapshot-manifest outputs/ten_ms_baseline_f4a0dec/snapshot_manifest.json
```

构建原生内核并按已有[标定数据说明](CALIBRATED_ROI_PIPELINE.md)与[留出数据说明](PUBLIC_HOLDOUT_V1.md)准备公开数据，然后在新的目录运行：

```text
python scripts/benchmarks/benchmark_realtime.py --snapshot outputs/ten_ms_baseline_f4a0dec/source_snapshot --snapshot-manifest outputs/ten_ms_baseline_f4a0dec/snapshot_manifest.json --observers lsd --external-motion --current-observer-workers 3 --current-observer-execution process --current-lsd-backend native --start-observers --live-frames 60 --preview-seven --output outputs/ten_ms_reproduced
python -m unittest discover -s tests -t . -v
```

只测 1080p 可加 `--suites synthetic`。省略 `--start-observers` 并换用新输出目录，可测包含首次工作进程启动的路径。串行或线程对照分别使用 `--current-observer-workers 1`，或 `--current-observer-workers 3 --current-observer-execution thread`；显式 Python 证据对照使用 `--current-lsd-backend python`。这些配置不保证具有相同速度，需分别测量。

每次比较新旧实现处理完全相同的输入、使用同一宽度档案，并轮换调用先后顺序。报告保存执行源码、C 源码、原生二进制和构建清单指纹，运行结束时再次核验；实际子进程的本地数值设置和原生指纹也单独记录。

- [正式汇总](../outputs/ten_ms_final/summary.json)、[正式总报告](../outputs/ten_ms_final/report.json)、[硬件记录](../outputs/ten_ms_final/hardware.json)、[测试日志](../outputs/ten_ms_final_unit_tests.txt)、[基线来源清单](../outputs/ten_ms_baseline_f4a0dec/snapshot_manifest.json)。
- [七图原图及合成对照](../outputs/ten_ms_final/seven_static/index.html)、[七图报告](../outputs/ten_ms_final/seven_static/report.json)、[七图逐帧记录](../outputs/ten_ms_final/seven_static/frames.jsonl)。
- 七图派生：[报告](../outputs/ten_ms_final/seven_derived/report.json)、[逐帧记录](../outputs/ten_ms_final/seven_derived/frames.jsonl)。
- TS 连续：[报告](../outputs/ten_ms_final/ts_worldcup/report.json)、[逐帧记录](../outputs/ten_ms_final/ts_worldcup/frames.jsonl)。
- 公开留出：[报告](../outputs/ten_ms_final/public_holdout/report.json)、[逐帧记录](../outputs/ten_ms_final/public_holdout/frames.jsonl)。
- 1080p 父线补充：[报告](../outputs/ten_ms_final/synthetic_parent_rescue/report.json)、[逐帧记录](../outputs/ten_ms_final/synthetic_parent_rescue/frames.jsonl)。
- 1080p 投影抖动：[报告](../outputs/ten_ms_final/synthetic_projection_jitter/report.json)、[逐帧记录](../outputs/ten_ms_final/synthetic_projection_jitter/frames.jsonl)。
- 1080p 变焦切镜遮挡：[报告](../outputs/ten_ms_final/synthetic_zoom_cut_occlusion/report.json)、[逐帧记录](../outputs/ten_ms_final/synthetic_zoom_cut_occlusion/frames.jsonl)。

公开广播媒体保留在本地缓存，只发布来源、统计和逐帧数字证据；不重复发布平台二进制或完整源码快照。
