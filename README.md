# VirtualAds 足球白线定位与保护

主系统提供 BGR 帧、整条父线与目标子段的投影端点和像素线宽。模块估计本帧父线的位置、方向，在规定子段生成 `protection_alpha`，供广告合成使用。

## 部署

**主系统只需 `core/`。** 在仓库根运行以下命令，或复制整个 `core/` 到目标机并在其中执行 `python -m pip install .`。包导入名为 `white_line`，也支持把 `core/white_line/` 直接放入应用命名空间。

```shell
python -m pip install ./core
```

| 部署内容 | 可用功能 |
| --- | --- |
| `core/` | OpenCV STD-LSD、外部投影与像素线宽、当前帧定位、有序平滑、同步乱序重排、ROI 保护及合成接口 |
| `core/` 加 CUDA 版 PyTorch | `lsd_backend="torch_parallel"`，使用 PyTorch 内置算子定位 |
| `core/` 加 `extras/` | 历史手写 CUDA 后端、可选 C 加速和多进程观察池；从仓库根执行 `python -m pip install ./core ./extras` |

## 初始化与多帧连续调用

**每路视频流创建一个实例，开播前预热一次，后续主镜头帧共用它。** 下例使用 1080p 和原生 PyTorch。外部已逐帧提供投影端点和像素线宽，预热只准备 GPU 缓冲区和计算图，无需再次测量线宽。CPU 部署把 `lsd_backend` 改为 `"opencv"` 即可。

```python
from white_line import FullLineSegmenter, SynchronousOrderedSegmenter

core = FullLineSegmenter(
    processing_mode="ordered",       # 允许包装器在直播中切回有序平滑
    estimate_motion=False,           # 使用上游提供的帧间运动
    observer_workers=1,
    independent_workers=0,
    diagnostics_level="minimal",
    observer_options={"lsd_backend": "torch_parallel"},
)
core.start_observers(frame_shape=(1080, 1920, 3))

processor = SynchronousOrderedSegmenter(
    core,
    processing_mode="independent",   # 需要从第一帧平滑时，这里改为 "ordered"
    first_input_seq=0,
    max_reorder=3,
    max_in_flight=5,
)
```

### 每帧传入什么

在主系统已有的前置处理线程中调用下面的函数。每个线程同步取得自己提交的那一帧的结果，返回后即可复用该帧的输入缓冲区。`parent_priors` 给出整条父线，用于定位；`priors` 给出需要保护的子段。两者均使用**该帧原图**的像素坐标和两端的完整线宽。

```python
def process_main_frame(frame_bgr, frame_id, pts_ms, *, parents, targets,
                       input_seq=None, shot_seq=None, occlusion_mask=None,
                       motion_h=None, motion_from_input_seq=None):
    return processor.process_projected(
        frame_bgr, frame_id, pts_ms,  # uint8 BGR 图像、源帧号、源时间戳（毫秒）
        parent_priors=parents, priors=targets,
        input_seq=input_seq, shot_seq=shot_seq,
        occlusion_mask=occlusion_mask,  # 可选，原图大小，非零表示遮挡
        motion_h=motion_h, motion_from_input_seq=motion_from_input_seq,
    )
```

例如一帧中只有中线可见时，可以传入下面两份投影；下一帧使用上游更新后的值。调用返回的 `result.regions` 中，每个有效区域的 `bbox` 和 `protection_alpha` 交给同一源帧的广告合成。

```python
parents = {"center_midline": {"endpoints": [[960, 100], [960, 1000]], "widths": [3.0, 7.0]}}
targets = {"center_midline": {"endpoints": [[960, 450], [960, 650]], "widths": [4.56, 5.44]}}
result = process_main_frame(frame_bgr, frame_id, pts_ms, parents=parents, targets=targets,
                            input_seq=input_seq, shot_seq=shot_seq)
```

### 乱序、切镜和模式切换

| 模式 | 调用约定 |
| --- | --- |
| `independent` | 每帧独立定位，无需等待前序帧，可省略 `input_seq`、`shot_seq` 和运动矩阵。同一 GPU 的同步调用仍共享计算资源。 |
| `ordered` | 筛选主镜头后、分发给前置线程前，为每个将提交的帧连续分配 `input_seq`。每帧同时传 `shot_seq`。同一镜头段内，按源顺序的 `frame_id` 和 `pts_ms` 严格递增。 |

- **乱序到达**时，三个线程即使按 `2、0、1` 进入，有序模式也按 `0、1、2` 处理。线程池要留出能执行早帧的线程；若单个线程先提交帧 2 并等待返回，它就无法继续提交帧 0。
- **切走再返回主镜头**时，递增 `shot_seq`，`input_seq` 接着编号。例如最后一帧是 `(input_seq=41, shot_seq=7)`，返回后的首帧用 `(42, 8)`。包装器会清除旧镜头历史，继续复用同一实例。
- **有序平滑**时，`motion_h` 是从上一成功处理帧的原图到当前原图的 `3×3` 矩阵，`motion_from_input_seq` 填上一成功帧的序号。对于 `process_projected()`，若 `estimate_motion=False` 且省略 `motion_h`，仍会重排，默认 EMA 不会融合上一帧位置。需要由模块估计运动时，在初始化时设 `estimate_motion=True`，相应增加 CPU 开销。

仅在所有在途调用返回后切换模式。切回有序模式时显式传入下一主镜头任务的序号，首帧会重置历史。收播后关闭包装器，它默认也会关闭核心。

```python
processor.set_processing_mode("ordered", first_input_seq=42)  # 假设下一任务序号为 42
# 之后需要关闭平滑时，在空闲边界调用 processor.set_processing_mode("independent")
# 收播并等待调用线程退出后
processor.close()
```

[可直接运行的核心示例](core/README.md) · [完整多线程调用与合成示例](examples/projected_endpoints_demo.py) · [投影接口](docs/PROJECTED_ENDPOINTS_INTEGRATION.md) · [Coding agent 接入说明](AGENT.md)

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [core](core/) | 可单独安装或复制的生产核心 |
| [extras](extras/) | 按需安装的加速器、进程池及相应源码和许可 |
| [examples](examples/) | 外部投影、多线程调用、模式切换及广告合成示例 |
| [tests](tests/) | 功能、并发、兼容性和隔离部署回归 |
| [experiments](experiments/) 和 [scripts](scripts/) | 样本准备、基准、评测、诊断和开发工具 |
| [white_line](white_line/) | 源码仓库兼容入口、历史实现与冻结基线 |

最新 PyTorch 后端的 387 帧测量、遮挡子集及统计口径见[原生 PyTorch 定位报告](docs/TORCH_PARALLEL_LINE.md)。其他入口见[仓库结构](docs/REPOSITORY_STRUCTURE.md)、[严格保护条带](docs/STRICT_PROTECTION_BAND.md)、[多线程同步调用](docs/SYNCHRONOUS_ORDERING.md)和[版本历史](docs/REPOSITORY_HISTORY.md)。

## 开发与验证

在仓库根执行以下命令。开发依赖用于旧算法与评测，运行生产核心可按上文独立安装。

```shell
python -m pip install "setuptools>=68" wheel -e ".[legacy-integration]"
python -m unittest discover -s tests -t .
python examples/projected_endpoints_demo.py --help
```
