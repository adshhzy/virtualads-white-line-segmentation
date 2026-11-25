# VirtualAds 足球白线定位与保护

每个主镜头帧都可以提交中线、左禁区前沿、右禁区前沿三组线。主系统提供 BGR 帧和本帧相机标定，模块投影三组线，判断哪些目标子段进入画面，校正位置和方向，并返回画内子段的 `protection_alpha`。已有全图像素端点和线宽的系统也可以直接提交三组投影。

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

## 自动投影三条线的最小调用

主系统提供每个主镜头帧及其标定，模块自行决定哪些子段入画。下面使用 `FullLineSegmenter` 的独立逐帧模式和默认 OpenCV 后端。调用同步返回本帧结果，可以直接放进现有的前置处理线程。

**1. 开播时配置三组地面端点和本场线宽。** 一路视频创建一个实例。同一场的父线和子段通常固定，只需传一次。以下坐标以球场中心为原点，单位为米，接入时换成本场拟合值。两组都按中线、左禁区前沿、右禁区前沿排列。父线用于采样定位，子段与对应父线共线且位于父线之内。

```python
from white_line import FullLineSegmenter

parents_world = [
    [(0, -34), (0, 34)],                 # 整条中线
    [(-36, -20.16), (-36, 20.16)],       # 左禁区前沿
    [(36, -20.16), (36, 20.16)],         # 右禁区前沿
]
targets_world = [
    [(0, -9.15), (0, 9.15)],             # 中圈内的中线
    [(-36, -7.32), (-36, 7.31)],         # 左侧规定保护的子段
    [(36, -7.32), (36, 7.31)],           # 右侧规定保护的子段
]
detector = FullLineSegmenter(
    processing_mode="independent",
    parent_segments_world=parents_world,
    segments_world=targets_world,
)
detector.freeze_widths(fallback_widths=0.12)
```

`0.12` 是示例，表示外部已知三条线的**完整物理宽度**均为 12 厘米。三条宽度不同时，传入以 `center_midline`、`left_penalty_front`、`right_penalty_front` 为键的宽度字典。如果构造时已传入本场冻结的 `width_profile`，可省略 `freeze_widths()`。

部署到 NVIDIA GPU 时，可在构造器中加 `observer_options={"lsd_backend": "torch_parallel"}`，开播前按实际帧尺寸调用一次 `detector.start_observers(frame_shape=(1080, 1920, 3))`。下面的逐帧接口相同。

**2. 每个主镜头帧调用一次。** 复用上面的实例，固定场地几何时，定位和分割只需下面这行 `process()`。独立模式允许多个线程乱序调用，调用方无需分配排序序号或判断哪条线入画。

```python
def on_main_frame(frame_bgr, frame_id, pts_ms, K, w2c):
    result = detector.process(frame_bgr, frame_id, pts_ms, K=K, w2c=w2c)
    return [(r.region_id, r.bbox, r.protection_alpha)
            for r in result.regions if r.status == "protected"]
```

- `frame_bgr` 是当前原图，形状为 `(H, W, 3)`，类型为 `uint8`，通道顺序为 BGR。`frame_id` 是源帧整数编号，`pts_ms` 是源时间戳，单位为毫秒。
- `K` 是与这张图匹配的 `3×3` 内参，`w2c` 是 `3×4` 或 `4×4` 的**世界到相机**外参。场地坐标和外参使用相同的原点、轴向和单位，图像与标定应采用相同的去畸变、裁剪和缩放。上游若直接给出地面到本帧像素的 `3×3` 单应矩阵，将两个标定参数替换为 `world_to_image=H`。
- 返回的列表可有 0 到 3 项。每项的 `bbox=(x0,y0,x1,y1)` 对应原图切片 `[y0:y1, x0:x1]`，`protection_alpha` 是该 ROI 大小的 `float32` 数组，1 表示保留原视频。底层的 `result.regions` 始终有三个身份槽，完全离屏的子段为 `out_of_frame`，其 ROI 和 alpha 均为 `None`。

**如果主系统每帧都提供三组端点**，在同一行调用中加两个参数即可。本帧使用新坐标，仍由模块判断三条线的可见范围。

```python
result = detector.process(
    frame_bgr, frame_id, pts_ms, K=K, w2c=w2c,
    parent_segments_world=parents_this_frame,   # (3, 2, 2)，整条父线
    segments_world=targets_this_frame,          # (3, 2, 2)，规定子段
)
```

**3. 收播时释放实例。** 等所有在途调用返回后执行一次 `detector.close()`。

<details>
<summary>用两帧合成标定验证接入（可直接接在步骤 1、2 的函数定义后运行）</summary>

```python
import numpy as np

frame = np.full((360, 640, 3), (32, 96, 42), dtype=np.uint8)
frame[:, 319:321] = 225
K = np.array([[700., 0., 320.], [0., 700., 180.], [0., 0., 1.]])
try:
    for frame_id, camera_x in enumerate((0., 36.)):
        w2c = np.diag([1., -1., -1., 1.])  # 相机位于场地上方 40 米，垂直向下
        w2c[:3, 3] = [-camera_x, 0., 40.]
        rois = on_main_frame(frame, frame_id, frame_id * 40., K, w2c)
        print(frame_id, [line_id for line_id, bbox, alpha in rois])
finally:
    detector.close()
```

预期第一帧输出 `0 ['center_midline']`，第二帧输出 `1 ['right_penalty_front']`。两帧使用同一套三线配置，仅更新标定。

</details>

## 初始化与多帧连续调用

**每路视频流创建一个实例，开播前准备好场次线宽和计算资源，后续主镜头帧共用它。** 下例使用 1080p 和原生 PyTorch。CPU 部署把 `lsd_backend` 改为 `"opencv"` 即可。

```python
from white_line import FullLineSegmenter, SynchronousOrderedSegmenter

core = FullLineSegmenter(
    processing_mode="ordered",       # 允许包装器在直播中切回有序平滑
    estimate_motion=False,           # 相机入口可用相邻标定推导地面运动
    observer_workers=1,
    independent_workers=0,
    diagnostics_level="minimal",
    observer_options={"lsd_backend": "torch_parallel"},
)
# 世界坐标入口需要冻结本场线宽。这里假设外部给出的三条线完整宽度均为 0.12 米。
# 实际接入可传按三个 ID 索引的宽度字典；若构造时已加载 width_profile，跳过此行。
core.freeze_widths(fallback_widths=0.12)
core.start_observers(frame_shape=(1080, 1920, 3))

processor = SynchronousOrderedSegmenter(
    core,
    processing_mode="independent",   # 需要从第一帧平滑时，这里改为 "ordered"
    first_input_seq=0,
    max_reorder=3,
    max_in_flight=5,
)
```

### 由模块投影三组线

用 `processor.process()` 让模块完成投影。下面的 `parents_world` 和 `targets_world` 均为 `(3, 2, 2)`，按**中线、左禁区前沿、右禁区前沿**排列。每项是地面上的两个端点，坐标系与相机标定一致。父线是整条观察线，子段是中圈内的中线或相应禁区弧下需要保护的一段。

```python
result = processor.process(
    frame_bgr, frame_id, pts_ms,
    K=K, w2c=w2c,                         # 本帧内参、世界到相机的外参
    parent_segments_world=parents_world,   # 三条父线的完整地面端点
    segments_world=targets_world,          # 三个保护子段的完整地面端点
    input_seq=input_seq, shot_seq=shot_seq,
)

# 交给同一源帧的渲染器，每项是线 ID、原图 ROI 和对应局部 alpha。
line_rois = [(r.region_id, r.bbox, r.protection_alpha)
             for r in result.regions if r.status == "protected"]
```

如果本场地面坐标固定，可把两组线传给 `FullLineSegmenter` 构造器一次，逐帧只更新帧和标定。若已知从地面到**当前原图像素**的单应矩阵，以 `world_to_image=H` 替换 `K=K, w2c=w2c`。只有相机内外参入口能检查物理前后深度。当前投影器会把穿过投影地平线、无法用一对有限端点表示的线段标为 `invalid_projection`。

画内判断使用有限子段的投影条带与原图的交集。两端都在画外但中间穿过画面，仍会处理画内部分。完全离屏的目标返回 `out_of_frame`，其 `bbox` 与 `protection_alpha` 均为 `None`。返回值始终保留三个 ID。独立模式跳过离屏子段的父线定位。有序模式可继续用画内父线维护历史。球员遮挡和缺漆不会使几何上入画的子段变成离屏，球员遮挡可通过 `occlusion_mask` 排除其定位证据。

### 上游已经投影到原图时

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

每帧直接传三个 ID 的完整记录，画外端点保留原值。下面这组 1920×1080 的输入只有中线入画，调用方仍提交三组。此入口使用本帧像素线宽，可省略初始化示例中的 `freeze_widths()`。

```python
line_x = {"center_midline": 960, "left_penalty_front": -180, "right_penalty_front": 2100}
parents = {key: {"endpoints": [[x, 100], [x, 1000]], "widths": [3.0, 7.0]}
           for key, x in line_x.items()}
targets = {key: {"endpoints": [[x, 450], [x, 650]], "widths": [4.56, 5.44]}
           for key, x in line_x.items()}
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
