# 可选 CUDA STD-LSD 定位

默认 `lsd_backend="opencv"`。`lsd_backend="cuda"` 选择原 CUDA 实现，`lsd_backend="cuda_optimized"` 选择优化实现。`observer_options["backend"]` 决定 CPU 上的归一化、边缘证据和采样实现。

```python
from white_line import FullLineSegmenter

core = FullLineSegmenter(
    processing_mode="independent",
    estimate_motion=False,
    observer_workers=1,
    independent_workers=0,
    observer_options={"backend": "python", "lsd_backend": "cuda_optimized"},
)
core.start_observers()
# 仍同步使用 core.process_projected(...)，用完调用 core.close()。
```

从源码仓库或部署包使用时，需要 NVIDIA CUDA 驱动、CUDA 版 PyTorch 及 NVRTC 运行库。Windows 可使用 CUDA PyTorch 随包提供的 NVRTC。建议在进入直播循环前调用 `start_observers()`，初始化阶段会编译并加载内核。明确请求 CUDA 后，如果初始化失败会报告错误。CPU 路径通过运行构造配置中的 `lsd_backend="opencv"` 使用，启动时无需导入 PyTorch。

CUDA 后端在单进程内复用上下文和缓冲，支持同步的 independent 和 ordered 模式。`observer_workers=1`、`observer_execution="thread"`、`independent_workers=0` 用于避免多个 CPU 工作进程分别创建 CUDA 上下文。同一进程的调用共享检测器资源，回读后各调用持有各自的结果。

实现对齐 [OpenCV 5.0.0 的 LSD 源码](https://raw.githubusercontent.com/opencv/opencv/5.0.0/modules/imgproc/src/lsd.cpp)。以下处理按原有顺序执行：

| 位置 | 步骤 |
|---|---|
| CPU | 投影条带的局部灰度重采样、遮挡有效性、归一化、OpenCV 原有高斯滤波和 `INTER_LINEAR_EXACT` 缩放。 |
| CUDA | 2×2 梯度与角度、稳定分桶、逐点更新方向的区域生长、梯度加权矩形拟合、STD 密度细化和端点还原。 |
| CPU | 回读有序线段，按原有逻辑验证边缘、配对和采样、合并去重、稳健 SVD 与子段位置修正。 |

GPU 上不同条带可并行。同一条带的区域生长保留像素和种子次序。在 Python 证据路径下，同一父线可一次提交多个条带，按形状分批并按原顺序返回。源文件和许可随可选扩展 wheel 打包，从仓库根运行 `python -m pip install ./core ./extras`。部署中使用不同 OpenCV 构建或设备时，应先运行本机对照。

优化路径把同一帧、相同尺寸的条带跨父线分批提交，再各自做证据验证和拟合。CUDA 内核把热数据保存在共享内存，提前并行计算区域生长需要的两组正弦余弦值，并压紧区域坐标的表示。种子顺序、邻点接纳顺序与浮点累加顺序相同。共享内存容量不足的大条带使用优化内核的全局内存入口。跨父线分批使用 `backend="python"`。

基准只测当前帧定位。输入是同一张原图、遮挡图和已投影的父线、子段与宽度，输出包括父线拟合和应用相同约束后的子段几何。同步墙钟计入 CUDA 上传与回读，CPU 时间为单进程所用的 CPU 时间。

```powershell
python scripts/benchmarks/benchmark_cuda_lsd.py --candidate cuda --evidence-backend python --live-frames 30 --output outputs/cuda_std_lsd_geometry_trial
```

该命令从源码仓库运行。真实 TS-WorldCup 图片需已按原项目数据清单缓存。对照输出目录中的逐帧 JSONL 保存输入哈希、两版位置、可用性、误差、耗时和工作量。

本机 RTX 4090、CUDA 12.8、OpenCV 5.0.0 的结果覆盖七张实拍 ROI、210 张派生帧、80 张 TS-WorldCup 实拍帧及 90 张 1080p 合成帧。58 帧带显式遮挡。两轮的 387 个输入哈希一一对应，534 个有效父线拟合和 566 个有效子段几何均逐字节一致，两版的输出可用性一致。该结果说明移植行为在本组输入上一致，实拍画面缺少用于宣称真实定位准确率的位置真值。

正式交错测试最终使用阻塞事件等待回读。单位 ms，CPU时间按同帧调用累计后的每帧平均计算。Windows 的进程 CPU 时钟粒度限制了小批量平均值的精度。

| 样本 | CPU 版进程 CPU/帧 | CUDA 版进程 CPU/帧 | CPU 版同步 P95 | CUDA 版同步 P95 |
|---|---:|---:|---:|---:|
| 80 张 TS-WorldCup 帧 | 4.30 | 3.71 | 5.58 | 13.79 |
| 210 张派生帧 | 5.43 | 4.17 | 7.43 | 38.01 |
| 30 张合成切镜与遮挡序列帧 | 12.50 | 17.19 | 14.37 | 187.67 |
| 上一行中显式遮挡的 9 帧 | 13.89 | 6.94 | 14.38 | 124.25 |

附加连续批测按后端聚合进程 CPU 时间，并对同一批输入交替顺序复验三次。80 张真实比赛帧中，CPU 版约 4.49 ms CPU/帧，CUDA 版为 3.52–5.08 ms，同步 P95 分别为 5.36–5.88 ms 和 14.24–14.89 ms。9 张合成遮挡帧中，CPU 版约 13.89 ms CPU/帧，CUDA 版为 6.94–8.68 ms，同步 P95 分别为 13.39–14.34 ms 和 18.71–19.41 ms。连续批测的遮挡 CUDA 延迟明显低于正式交错测试，部署预算应保留两种结果。

初版流同步回放保存在 `outputs/cuda_std_lsd_geometry_v1/`，阻塞事件版的完整结果在 `outputs/cuda_std_lsd_geometry_blocking/`。严格保留逐点区域生长次序，使单条带内的并行空间有限。当前 CUDA 后端用于等价性验证，实拍 CPU 时间收益未在复验中稳定出现，同步延迟高于 CPU 基线，直播仍推荐使用 CPU 默认路径。

## 优化版三路复测

复用归档的 387 组原图、遮挡数据和投影几何，并逐帧核对输入指纹。CPU、原 CUDA、优化 CUDA 对 534 个有效父线拟合和 566 个有效子段给出逐字节相同的几何，拟合可用性和用于修正的判定也一致。这里比较的是业务定位输出。

| 数据 | CPU 同步 P95 | 原 CUDA 同步 P95 | 优化 CUDA 同步 P95 | 优化 CUDA <10 ms |
|---|---:|---:|---:|---:|
| 全部 387 帧 | 13.34 ms | 112.19 ms | 40.08 ms | 50/387 |
| TS-WorldCup 实拍 80 帧 | 6.11 ms | 13.73 ms | 12.77 ms | 50/80 |
| 带遮挡的派生帧 49 帧 | 8.55 ms | 34.94 ms | 31.00 ms | 0/49 |
| 三线同现的合成遮挡帧 9 帧 | 14.42 ms | 128.68 ms | 47.82 ms | 0/9 |

另跑带插桩的回放。下表为每帧平均 ms，按先后提交的批次累加 GPU 事件时间。区域生长分项只取每批最慢条带的内核时间，包含 STD 细化触发的二次生长。CPU 的回读等待与 GPU 执行和传输重合。

| 样本和版本 | 批次/帧 | GPU 上传 | GPU 区域生长 | GPU 内核总计 | GPU 回读 | 主线程等待 |
|---|---:|---:|---:|---:|---:|---:|
| 派生遮挡，原 CUDA | 1.73 | 0.07 | 11.73 | 20.67 | 0.31 | 21.02 |
| 派生遮挡，优化 CUDA | 1.73 | 0.06 | 9.91 | 17.37 | 0.30 | 17.69 |
| 三线遮挡，原 CUDA | 3.00 | 0.13 | 22.54 | 37.37 | 0.21 | 37.74 |
| 三线遮挡，优化 CUDA | 1.00 | 0.05 | 7.61 | 12.43 | 0.07 | 12.51 |

区域生长依赖前一个接受的像素更新方向，单条带由一个线程顺序完成。原 CUDA 在三线同现时逐条提交三批计算，等待累积。分批优化只合并尺寸相同的条带，派生帧仍有多个尺寸组。这批派生帧中，带遮挡组原 CUDA 平均内核 20.67 ms，无显式遮挡组为 21.28 ms。

预加载帧并按后端连续调用，交替顺序复测三次。下表为三轮平均的单进程 CPU 时间。实拍和合成遮挡样本相对 CPU 版有所下降，带遮挡的派生帧 CPU 开销增加。优化版的同步延迟仍超出 10 ms 预算，正式计时在进入单帧调用前清空上一批 GPU 工作。

| 数据 | CPU 版进程 CPU/帧 | 原 CUDA 进程 CPU/帧 | 优化 CUDA 进程 CPU/帧 |
|---|---:|---:|---:|
| TS-WorldCup 实拍 80 帧 | 4.56 ms | 5.14 ms | 3.78 ms |
| 带遮挡的派生帧 49 帧 | 5.00 ms | 6.80 ms | 7.76 ms |
| 三线同现的合成遮挡帧 9 帧 | 12.15 ms | 9.26 ms | 9.26 ms |

预加载复测的优化版同步 P95 为实拍 12.13–14.19 ms、派生遮挡 32.56–37.13 ms、三线遮挡 12.63–13.16 ms。预加载结果与正式交错回放的尾延迟不同，两种复测均超出 10 ms 预算。

在源码仓库中可运行三个独立量测。每个命令使用新的输出目录，复用 `--reference-root` 指定的阻塞事件基线归档。

```powershell
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --mode formal --output outputs/cuda_optimized_formal_replay
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --mode profile --profile-frames 0 --methods cuda cuda_optimized --output outputs/cuda_optimized_profile_replay
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --mode cpu-window --suites real --output outputs/cuda_optimized_cpu_real_replay
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --mode cpu-window --suites derived synthetic --cpu-window-occluded-only --output outputs/cuda_optimized_cpu_occlusion_replay
```
