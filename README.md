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

现有 VirtualAds 输出进程可直接运行 `python examples/pipe_out_process_demo.py`。示例默认启用 Torch 合批，依次演示无畸变、带畸变和非主镜头帧，并校验两路广告收到的保护 ROI。[完整 PipeOutProcess 源码](examples/pipe_out_process_demo.py) · [运行与合入位置](docs/PROJECTED_ENDPOINTS_INTEGRATION.md#运行完整输出子进程示例)

## 上游提供像素端点时的直播接入

每帧从上游取得三条完整父线 `parent_priors`、三个保护子段 `priors` 和各自两端的投影线宽。父线提供定位证据，广告仅保护对应子段。三组可以全部传入，模块会判断可见性。当前 NVIDIA 主系统使用原生 PyTorch 的独立逐帧模式。

```python
import torch
from white_line import FullLineSegmenter, attach_protection

gpu = 0  # 换成分配给本输出进程的 CUDA 设备编号
detector = FullLineSegmenter(
    processing_mode="independent",
    independent_correction_mode="evidence",
    retry_rejected_targets=True,
    retry_blurred_targets=True,
    diagnostics_level="minimal",
    observer_options={"lsd_backend": "torch_parallel", "merge_target_reviews": True},
)
with torch.cuda.device(gpu):
    detector.start_observers(frame_shape=(1080, 1920, 3))  # 开播前一次

def on_projected_main_frame(frame_bgr, frame_id, parents, targets, data_dict, pts_ms=0.0):
    with torch.cuda.device(gpu):  # 每个调用线程选同一设备
        result = detector.process_projected(
            frame_bgr, frame_id, pts_ms, parent_priors=parents, priors=targets,
        )
    active = [r for r in result.regions if r.status == "protected"]
    return attach_protection(data_dict, active)  # 传给本帧已有的 GPU 渲染器
```

- `parents` 和 `targets` 均以 `center_midline`、`left_penalty_front`、`right_penalty_front` 为键。每条记录形如 `{"endpoints": [[960, 100], [960, 1000]], "widths": [3.0, 7.0]}`。输入是广告合成前的 BGR `uint8` 原图，端点是原图坐标，宽度是各端沿法向的完整像素宽度。子段必须位于同 ID 的父线上。画外端点可原样传入。
- `timestamp_ms` 是必填参数。独立模式没有 PTS 时传 `0.0` 即可，有序模式使用以毫秒计的真实源时间戳。外部线程可以乱序调用独立模式，各自同步取回本帧结果，同一 GPU 的共享资源仍可能等待。
- `r.bbox=(x0,y0,x1,y1)` 对应切片 `[y0:y1, x0:x1]`。`r.protection_alpha` 为 ROI 大小的 `float32`，1 保留本帧原像素。每次传入本帧新鲜的 `data_dict`，与人物等完整前景按最大值合并；已有渲染器设 `mask_radius=0`。收播后先收齐在途调用，再执行 `detector.close()`。
- 使用现有 `PipeOutProcess` 时显式设置 `config.white_line_merge_target_reviews = True`。适配器默认使用 `torch_parallel` 并开启常规及模糊子段复核，合批开关默认关闭。像素入口直接使用传入线宽。走相机入口时需要预先冻结本场物理线宽。

[可直接运行的三线投影示例](core/README.md) · [主系统的场地索引、畸变处理及配置](docs/PROJECTED_ENDPOINTS_INTEGRATION.md#virtualads-adapter) · [104 张实拍核心接口耗时](docs/TORCH_PARALLEL_LINE.md#live-104)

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
    independent_correction_mode="evidence",
    parent_segments_world=parents_world,
    segments_world=targets_world,
)
detector.freeze_widths(fallback_widths=0.12)
```

示例以单帧贴线精度为优先。`evidence` 在本帧拟合通过检查后，按拟合的中心线和方向摆放目标子段，宽度取本帧投影值。缺少有效观测时回退到投影。省略 `independent_correction_mode` 会使用兼容策略 `bounded`，按置信度缩放校正量并限制最大位移。

`0.12` 是示例，表示外部已知三条线的**完整物理宽度**均为 12 厘米。三条宽度不同时，传入以 `center_midline`、`left_penalty_front`、`right_penalty_front` 为键的宽度字典。如果构造时已传入本场冻结的 `width_profile`，可省略 `freeze_widths()`。

部署到 NVIDIA GPU 时，可在构造器中加 `observer_options={"lsd_backend": "torch_parallel"}`，开播前按实际帧尺寸调用一次 `detector.start_observers(frame_shape=(1080, 1920, 3))`。下面的逐帧接口相同。

在上述 GPU 独立逐帧配置中，加 `retry_rejected_targets=True` 可在整条父线拟合失败或画内子段只有一端依赖外推时，对规定子段复核。替换已通过的父线需要局部证据同时支持两端，在原有支持的一端与父线吻合，并确认外推端偏离了超过半线宽。库默认关闭复核，主系统可设置 `config.white_line_retry_rejected_targets=False` 切回仅用父线的模式。

对于 1080p 中边界模糊的细线，可同时启用 `retry_blurred_targets=True`。当子段因支持不足被拒时，观察器使用较宽剖面测量漆心。若画边短段的证据只能确认平移，将单帧修正限制在法向并保留投影方向。保护带沿用输入的两个投影线宽。主系统的 Torch 路径默认启用，设置 `config.white_line_retry_blurred_targets=False` 可恢复只做常规子段复核的版本。[验收条件](core/README.md)

**2. 每个主镜头帧调用一次。** 复用上面的实例，固定场地几何时，定位和分割只需下面这行 `process()`。独立模式允许多个线程乱序调用，调用方无需分配排序序号或判断哪条线入画。

```python
def on_main_frame(frame_bgr, frame_id, pts_ms, K, w2c):
    result = detector.process(frame_bgr, frame_id, pts_ms, K=K, w2c=w2c)
    return [(r.region_id, r.bbox, r.protection_alpha)
            for r in result.regions if r.status == "protected"]
```

- `frame_bgr` 是当前原图，形状为 `(H, W, 3)`，类型为 `uint8`，通道顺序为 BGR。`frame_id` 是源帧整数编号，`pts_ms` 是源时间戳，单位为毫秒。
- `K` 是与这张图匹配的 `3×3` 内参，`w2c` 是 `3×4` 或 `4×4` 的**世界到相机**外参。场地坐标和外参使用相同的原点、轴向和单位，这一路使用针孔投影。保留镜头畸变的原图走上面的像素端点入口，由适配器把三组端点和漆边正向投影到原图。上游若直接给出地面到本帧像素的 `3×3` 单应矩阵，将两个标定参数替换为 `world_to_image=H`。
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

## 多线程、有序平滑与切镜

如果前置处理会打乱三帧以内的到达顺序，同时需要有序平滑，用 `SynchronousOrderedSegmenter` 包住一个默认模式为 `ordered` 的核心，所有线程都调用包装器。若起播先用独立模式，可在包装器上设 `processing_mode="independent"`。下面展示有序起播的配置。

```python
from white_line import FullLineSegmenter, SynchronousOrderedSegmenter

core = FullLineSegmenter(
    processing_mode="ordered", estimate_motion=False,
    independent_correction_mode="evidence",
    retry_rejected_targets=True, retry_blurred_targets=True,
    diagnostics_level="minimal",
    observer_options={"lsd_backend": "torch_parallel", "merge_target_reviews": True},
)
core.start_observers(frame_shape=(1080, 1920, 3))
processor = SynchronousOrderedSegmenter(
    core, processing_mode="ordered", first_input_seq=0, max_reorder=3, max_in_flight=5,
)
```

1. 筛出主镜头后，在分发前置任务前分配连续 `input_seq`。有序调用用 `processor.process_projected(frame, frame_id, pts_ms, priors=targets, parent_priors=parents, input_seq=input_seq, shot_seq=shot_seq)`。单个线程会阻塞到自己的结果就绪，调度时要给最早缺失的帧留可运行的线程。
2. 切走再返回主镜头时递增 `shot_seq`，`input_seq` 连续。像素入口用 `motion_h` 和 `motion_from_input_seq` 对齐上一成功帧；也可在构造时启用 `estimate_motion=True` 由核心估计运动。示例关闭运动估计，未提供运动时默认 EMA 不融合上一帧位置。
3. 切换前停止新提交、收齐在途返回。`processor.set_processing_mode("independent")` 关闭帧间平滑。切回用 `processor.set_processing_mode("ordered", first_input_seq=next_seq)`。合批子段复核用于独立模式。收播后调用 `processor.close()`。

[完整多线程调用与广告合成示例](examples/projected_endpoints_demo.py) · [接口合同](docs/PROJECTED_ENDPOINTS_INTEGRATION.md) · [Coding agent 接入说明](AGENT.md)

## 仓库导航

| 位置 | 内容 |
| --- | --- |
| [core](core/) | 可单独安装或复制的生产核心 |
| [extras](extras/) | 按需安装的加速器、进程池及相应源码和许可 |
| [examples](examples/) | 外部投影、多线程调用、模式切换及广告合成示例 |
| [tests](tests/) | 功能、并发、兼容性和隔离部署回归 |
| [experiments](experiments/) 和 [scripts](scripts/) | 样本准备、基准、评测、诊断和开发工具 |
| [white_line](white_line/) | 源码仓库兼容入口、历史实现与冻结基线 |

104 张预热帧的同步核心接口测量，以及早期 387 帧的定位后端对照，见[原生 PyTorch 定位报告](docs/TORCH_PARALLEL_LINE.md)。其他入口见[仓库结构](docs/REPOSITORY_STRUCTURE.md)、[严格保护条带](docs/STRICT_PROTECTION_BAND.md)、[多线程同步调用](docs/SYNCHRONOUS_ORDERING.md)和[版本历史](docs/REPOSITORY_HISTORY.md)。

## 开发与验证

在仓库根执行以下命令。开发依赖用于旧算法与评测，运行生产核心可按上文独立安装。

```shell
python -m pip install "setuptools>=68" wheel -e ".[legacy-integration]"
python -m unittest discover -s tests -t .
python examples/projected_endpoints_demo.py --help
```
