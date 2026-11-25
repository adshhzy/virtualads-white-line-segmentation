# PyTorch 内置算子白线定位

`torch_parallel` 使用 CUDA 版 PyTorch 的张量算子完成当前帧的父线定位。它与 `cuda_parallel` 共用投影输入、子段修正、证据不足时的处理和外部线宽。CPU、两个 CUDA STD-LSD 后端和手写 CUDA 并行定位均可单独选择。

```python
from white_line import FullLineSegmenter

core = FullLineSegmenter(
    processing_mode="independent",
    observer_workers=1,
    independent_workers=0,
    observer_options={"lsd_backend": "torch_parallel"},
)
core.start_observers(frame_shape=(1080, 1920, 3))
# 使用原有的同步 core.process_projected(...) 传入父线、子段端点和像素宽度。
```

直接取父线观测时，也可给 `white_line.parallel_line.observe_parallel_parents` 传 `lsd_backend="torch_parallel"`。CPU 侧只在借用当前帧的期限内读取图像和遮挡数据，返回的观测归调用者所有。多个外部线程可以同步调用，同设备的检测请求串行使用持久缓冲区。

PyTorch 在 GPU 上计算每条父线的法向亮度剖面，逐邻点处理双线性插值中的遮挡，评估 65 个中心偏移和三种表观宽度。1089 组端点偏移分别获得跨剖面的投票分数。歧义判定、亚像素峰值、三轮稳健加权拟合、置信度以及协方差都在设备上计算。多父线分散在远离彼此的位置时，上传各线需要的局部矩形能省去大片无关草地的数据传输。

`start_observers` 使用 `torch.cuda.CUDAGraph` 预先记录 1、2、3 条线的张量运算。不同帧的图像内容、遮挡、ROI 尺寸和投影几何通过设备缓冲区传入，每次调用重放运算并等待小型几何结果回读。输入工作区扩容或首次直接调用可能触发录图。运行依赖是支持 CUDA Graph 的 CUDA 版 PyTorch 和驱动。此路径无需构建 CUDA 扩展，也无需安装 Triton。

## 当前实现与复测方法

对外的 `torch_parallel` 选项和投影输入沿用原接口。当前版本有四处改动。

- **按可见长度安排计算。** 单线按实际剖面数向上选 64、80、112、160 行之一。双线和三线仍选 64 或 160 行。提交的有效采样点和全部 1,089 组拟合假设均保留。
- **复用中心亮度。** 三个候选宽度共用同一中心读数，每个偏移处的探针从 21 次降为 19 次。沿一维剖面插值时用张量视图提供第二个坐标，省去二维坐标缓冲区的写入。遮挡仍逐插值邻点判定。
- **复用固定的投票几何。** 预热时缓存纵向位置、四段归属和候选线之间的相对距离。同一设备重复利用这些表。三轮稳健拟合在 FP32 下使用 `torch.linalg.cross` 同时求两个回归系数的分子和公共行列式。
- **合并上传并预录回读。** 图像单独上传，投影参数与可选遮挡掩码放进同一个锁页缓冲区一次上传。每条父线的 12 个结果值在图重放时写回固定主机缓冲区，同步返回前等待本帧完成。同一设备的多个调用方仍互斥使用这组缓冲区。

各项运算只依赖常规 PyTorch 张量算子和已有的 PyTorch CUDA Graph 接口。基线放在 `experiments/benchmarks/baselines/torch_parallel_v1`，合入主系统时只需带上 `core/white_line`。复测命令从仓库根目录运行，要求上次 387 帧的结果归档和对应原始数据都在本机。

```powershell
python scripts/benchmarks/benchmark_torch_parallel_revision.py --cpu-passes 5 --output outputs/torch_revision_replay
python scripts/benchmarks/benchmark_torch_parallel_revision.py --cpu-passes 3 --cpu-repeats 2 --output outputs/torch_revision_replay_again
```

### 新旧 PyTorch 版本配对结果

RTX 4090，PyTorch 2.9.1+cu128。每轮使用相同的 387 帧，逐帧核对归档输入与旧版输出。两种版本轮流先运行，同步到各自的私有流。下表为一次调用取得本帧子段位置和方向的 P95，单位 ms。计时含传输、同步和子段修正，预热、上游相机估计和渲染在计时区间之外。

| 帧集 | 数量 | 主测旧版 | 主测新版 | 第二轮旧版 | 第二轮新版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 387 | 5.67 | 5.13 | 8.47 | 7.57 |
| 单线 | 297 | 2.99 | 2.58 | 1.60 | 1.46 |
| 三线 | 90 | 9.50 | 7.70 | 10.10 | 9.34 |
| 真实转播连续帧 | 80 | 3.03 | 2.57 | 1.66 | 1.46 |
| 7 张困难原图 | 7 | 2.30 | 2.32 | 1.55 | 1.26 |
| 有显式遮挡 | 58 | 7.47 | 6.83 | 7.78 | 6.65 |
| 其中，三线合成遮挡 | 9 | 7.89 | 8.27 | 8.99 | 8.81 |

主测新版有 61% 的帧更快，第二轮为 88%，同帧耗时差的中位数分别为 0.146 和 0.159 ms。新版主测中最大耗时 9.00 ms，第二轮有两张三线帧超过 10 ms，最大 12.74 ms。三线遮挡子集的 P95 在两轮间有升有降。这批归档没有双线帧。

单个版本连续调用时另外测量进程 CPU 时间，生成帧、求投影和核对指纹均在窗口外。主测每个版本 7,740 次，旧版和新版 CPU 时间分别为 0.900 和 0.797 ms/帧，同步 P95 分别为 2.99 和 2.60 ms。第二轮每个版本 2,322 次，CPU 时间分别为 0.781 和 0.774 ms/帧，同步 P95 分别为 2.09 和 1.81 ms。主测遮挡集 1,160 次，CPU 时间分别为 0.754 和 0.687 ms/帧，同步 P95 分别为 2.22 和 2.26 ms。两轮均无外部调用方排队，绝对耗时随运行条件变化。

两轮均有 535 个共同有效的父线拟合、566 个共同有效的输出子段，567 个提供父线的槽位中没有接受、回退或原因变化。最终子段相对旧版的最大法向差为 5.25×10⁻⁷ px，最大方向差为 7.24×10⁻⁸ 度。9 张合成遮挡帧的 27 条线全部定位，相对独立真值的子段法向误差 P95 为 0.0240 px。图像来源的样本只有新旧算法一致性对照。

新增两个单线行数档位和拟合常量占用了一些显存。同一进程按旧版、新版顺序预热时，PyTorch 分配器记录的已分配显存增量分别为 18.03 和 23.93 MiB，保留显存增量分别为 176 和 206 MiB。逐帧记录保存在本机 `outputs/torch_native_optimization/{final,final_repeat}/`，本页包含两轮的汇总数据。

## 首版与其他后端的历史对照

RTX 4090、PyTorch 2.9.1+cu128、1080p 输入上限。五个后端交错处理同一份输入，每帧核对图像、遮挡和投影几何。同步耗时从本帧定位调用计至主机取得定位结果，包含准备 ROI、传输、等待以及子段几何修正。相机估计、渲染和启动预热均在计时区间之外。纯 PyTorch 在本次五路共用进程中初始化并预录图用时 285 ms。

| 帧集 | 帧数 | OpenCV CPU | 原 CUDA STD-LSD | 优化 CUDA STD-LSD | 手写并行 CUDA | 纯 PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 | 387 | 13.11 | 121.79 | 42.88 | 4.83 | 6.98 |
| 真实转播连续帧 | 80 | 5.55 | 14.06 | 12.22 | 1.11 | 1.75 |
| 7 张困难原图 | 7 | 6.67 | 32.58 | 29.51 | 1.50 | 1.73 |
| 有显式遮挡掩码的全部帧 | 58 | 13.91 | 127.53 | 49.85 | 5.44 | 7.67 |
| 其中，困难图派生的单线遮挡 | 49 | 7.11 | 35.99 | 33.60 | 1.80 | 1.77 |
| 其中，1080p 三线合成遮挡 | 9 | 14.07 | 145.18 | 53.84 | 7.07 | 9.03 |

表中均为同步 P95，单位 ms。387 帧由 7 张困难原图、210 张派生帧、80 张转播连续帧和 90 张三线合成帧组成。在这轮交错复测中，纯 PyTorch 最大耗时 9.62 ms。三线遮挡组仅有 9 帧，离 10 ms 预算最近。本组覆盖单线和三线，双线有预录图和接口支持，未单列实测性能。

定位偏差按最终子段两端较大的法向距离计算。手写并行 CUDA 和纯 PyTorch 在全部 535 个共同有效的父线观测上做出了相同的接受决定，所有其余槽位的缺失和回退决定也一致。566 个最终有效子段的最大法向差为 0.00000315 px（向上取整），全帧几何逐字节相同的有 34/387 帧。

| 对照参考 | 组别 | 子段端点法向差 P95（px） | 方向差 P95（度） |
| --- | --- | ---: | ---: |
| OpenCV CPU | 全部 | 0.674 | 0.0524 |
| OpenCV CPU | 真实转播连续帧 | 0.294 | 0.0568 |
| OpenCV CPU | 49 张困难图派生遮挡 | 1.841 | 0.0778 |
| OpenCV CPU | 9 张三线合成遮挡 | 0.153 | 0.0078 |
| 独立生成的线段真值 | 9 张三线合成遮挡、27 个子段 | 0.024 | 0.00176 |

49 张困难图派生遮挡中，纯 PyTorch 和手写并行 CUDA 各接受 42 次父线观测，其余 7 次使用投影回退。CPU 接受 41 次。实拍组缺少逐帧人工真值，其中的差值只能说明算法间的一致程度。9 张合成遮挡帧的 27 个父线观测全部有效。真值表中的法向误差衡量白线的横向偏移，同组端点二维欧氏距离 P95 为 2.20 px，其中包含沿白线的误差。

### 首版的 CPU 开销与重复调用

输入预先加载，单个后端连续同步调用。全量 387 帧各回放 9 次，另将 58 张带显式遮挡的帧各回放 12 次。进程 CPU 时间包含所有进程内线程，按实际调用次数加权。单核占用率为进程 CPU 时间除以连续调用的墙钟时间，表示尽快处理下一帧时占用的核数百分比。比较固定帧率的 CPU 预算时使用 CPU ms/帧。

| 后端 | 全量 CPU ms/帧 | 全速连续调用的单核占用率 | 遮挡 CPU ms/帧 | 全量连续调用同步 P95（ms） |
| --- | ---: | ---: | ---: | ---: |
| OpenCV CPU | 6.343 | 99.1% | 5.994 | 12.44 |
| 原 CUDA STD-LSD | 7.676 | 32.4% | 7.700 | 39.31 |
| 优化 CUDA STD-LSD | 6.778 | 35.4% | 6.308 | 33.86 |
| 手写并行 CUDA | 0.852 | 78.8% | 0.831 | 3.29 |
| 纯 PyTorch | 0.866 | 55.5% | 0.741 | 3.30 |

纯 PyTorch 的 3,483 次全量调用中有一次达到 29.20 ms，发生在困难图派生集序号 75 的单线遮挡帧。单独复测遮挡集的 696 次调用，P95 为 2.22 ms，最大 2.56 ms。预算结论适用于预热后的单调用方测试；多调用方排队和主系统共用 GPU 的延迟需在集成环境测量。

以下命令用当前代码重测五个后端。每轮使用新的输出目录，原始输入归档位于 `outputs/cuda_std_lsd_geometry_blocking`。上文的新旧版本配对脚本会加载冻结源码，可复验首版 PyTorch 的逐帧几何输出。

```powershell
$methods = @("cpu", "cuda", "cuda_optimized", "cuda_parallel", "torch_parallel")
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --methods $methods --output outputs/torch_builtin_replay/formal
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --methods $methods --mode cpu-window --cpu-window-passes 3 --output outputs/torch_builtin_replay/cpu_all
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --methods $methods --mode cpu-window --suites derived synthetic --cpu-window-occluded-only --cpu-window-passes 4 --output outputs/torch_builtin_replay/cpu_occlusion
```
