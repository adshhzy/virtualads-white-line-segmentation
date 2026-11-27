# 白线定位与子段保护

将本目录整体复制到目标机，执行 `python -m pip install .`。也可以直接将 `white_line/` 复制进应用包。运行要求 Python 3.10+、NumPy 和 OpenCV。使用 `torch_parallel` 时，另行安装与目标 NVIDIA 驱动匹配的 CUDA 版 PyTorch。

## 用两帧检查 GPU 接入

在主系统使用的 Python 环境中先执行 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`，确认输出 `True`。下面的代码可独立运行。它模拟上游逐帧交付端点，第一帧只有中线入画，第二帧左禁区前沿也进入画面。生产中用本帧标定得到的 `parents` 和 `targets` 替换示例数据，整场复用同一个实例。

```python
import numpy as np
import torch
from white_line import FullLineSegmenter, attach_protection

frame_shape = (1080, 1920, 3)
with torch.cuda.device(0), FullLineSegmenter(
    processing_mode="independent", independent_correction_mode="evidence",
    retry_rejected_targets=True, retry_blurred_targets=True,
    diagnostics_level="minimal",
    observer_options={"lsd_backend": "torch_parallel", "merge_target_reviews": True},
) as detector:
    detector.start_observers(frame_shape=frame_shape)
    for frame_id, left_x in enumerate((-180, 420)):
        frame = np.full(frame_shape, (32, 96, 42), dtype=np.uint8)
        axes = {"center_midline": 960, "left_penalty_front": left_x, "right_penalty_front": 2100}
        parents, targets = {}, {}
        for key, x in axes.items():
            parents[key] = {"endpoints": [[x, 80], [x, 1000]], "widths": [5., 5.]}
            targets[key] = {"endpoints": [[x, 440], [x, 650]], "widths": [5., 5.]}
            if 0 <= x < frame_shape[1]:  # 仅生成测试原图；三组端点都已经写入
                frame[80:1001, x:x+5] = 225

        result = detector.process_projected(frame, frame_id, 0.0, priors=targets, parent_priors=parents)
        active = [r for r in result.regions if r.status == "protected"]
        render_data = attach_protection({"frame_id": frame_id}, active)
        assert len(result.regions) == 3
        assert len(render_data["mask_coor_list"]) == len(active) == frame_id + 1
        for r in active:
            x0, y0, x1, y1 = r.bbox
            assert r.protection_alpha.shape == (y1-y0, x1-x0)
            print(frame_id, r.region_id, r.bbox, result.diagnostics["parents"][r.region_id]["observation_used"])
```

`process_projected` 的第三个参数 `timestamp_ms` 必须传入，独立模式允许固定为 `0.0`。每个主镜头调用都返回本帧的三个身份槽，画外目标返回空 ROI。完整像素线宽范围为 `(0,64]`，画外端点可保留负坐标或超过图像尺寸。父线负责定位，`targets` 决定保护长度，`protection_geometry.p0/p1` 为修正后的全图端点。

多 GPU 系统在初始化和各调用线程中选择同一目标设备。切镜后继续用独立模式即可，等待线程退出后关闭实例。需要有序平滑和三帧内重排时，以 `processing_mode="ordered"` 建立核心，再使用 `SynchronousOrderedSegmenter` 指定运行模式。

## 在 CPU 上检查接口

以下示例可直接运行。每帧提交三组完整投影，模块自动选出与画面相交的目标子段。例图为 320×240，只有中线在画内。

```python
import numpy as np
from white_line import FullLineSegmenter

frame = np.full((240, 320, 3), (32, 96, 42), dtype=np.uint8)
frame[:, 158:163] = 225
line_x = {"center_midline": 159, "left_penalty_front": -50, "right_penalty_front": 380}
parent = {key: {"endpoints": [[x, 8], [x, 232]], "widths": [5, 5]}
          for key, x in line_x.items()}
target = {key: {"endpoints": [[x, 80], [x, 160]], "widths": [5, 5]}
          for key, x in line_x.items()}

with FullLineSegmenter(processing_mode="independent", estimate_motion=False,
                       independent_correction_mode="evidence",
                       observer_options={"lsd_backend": "opencv"}) as detector:
    detector.start_observers(frame_shape=frame.shape)
    result = detector.process_projected(frame, 1, 0.0, priors=target, parent_priors=parent)
    for r in result.regions:
        print(r.region_id, r.status, r.bbox)
```

## 定位与复核参数

`independent_correction_mode="evidence"` 完整采用本帧有效拟合的位置和方向，缺少有效观测时回退投影。省略该参数会使用有置信加权和校正上限的 `bounded` 策略。

使用 `torch_parallel` 和独立 `evidence` 模式时，可在构造器加 `retry_rejected_targets=True`。父线被拒后，同一观察器在规定子段复核。已通过的父线若只有一端靠外推，也可触发复核：该端的外侧三分之一区间及更远的父线上都没有内点，另一端至少有两个内点。替换时要求局部拟合在两端各有至少两个内点，与父线在已支持端相差不超过当地半线宽、在外推端相差超过半线宽。局部复核还要求内点跨度覆盖至少一半画内子段及两倍最小采样跨度（默认 64 px），支持区间中部至少有两个内点。库默认关闭此复核，主系统接入默认开启。

同时加 `retry_blurred_targets=True` 可复核返回 `insufficient_parallel_support` 的子段。采样剖面宽度为 `hypot(投影线宽, 5 px)`，输出使用输入的两端投影宽度。至少半数采样站成为内点，且内点跨越完整子段的一半时，可采用局部位置和方向。若因画边截断而达不到完整跨度，小幅法向平移另行验收。内点须跨越画内长度的 85%，两端各至少两个。测得的两端漆心均须在先验条带的同一侧外部、仍在模糊观测半宽内，且两端位移之差的一半须落在当地较小的投影半宽内。通过后保持投影方向，仅向漆心平移，最大位移取画内最小投影半宽，使原投影中心仍位于修正后的几何带宽内。`observation.visible_translation_only=True` 表示采用此路径。

上述 GPU 示例用 `merge_target_reviews=True` 将父线、子段和模糊复核合批，仍按各自的证据验收。

请在比赛预热阶段调用 `start_observers`。首次启用时，PyTorch 会跟踪张量运算，并为有、无外部遮挡掩码和各个批大小预先录制 CUDA Graph。直播时继续使用同一实例和原有同步接口。省略 `merge_target_reviews` 或传入 `False` 即使用按需逐轮复核。主系统 `PipeOutProcess` 的对应配置为 `white_line_merge_target_reviews`，默认关闭。

启用合批后，双线画面里的长父线与短子段会按各自的采样数自动分组。满足条件时，两组在同一张 CUDA Graph 的不同流中执行，调用方同步一次即可取得整帧结果。局部子段超过 48 个采样位置时自动使用通用合批路径。双线的普通子段与模糊复核若共用采样位置和上传区域，且满足无外部遮挡掩码、半像素采样与 ROI 容量条件，核心会在同一张图中上传本帧 ROI、计算亮度，再分别拟合父线和子段。此优化沿用原有参数和同步返回接口。

## 在主系统计时

要测核心从调用到返回的耗时，可以在公开方法两侧读取墙钟，并逐帧扣除返回的 `protection_raster`。当前版本将 ROI 坐标平移计入几何准备，`protection_raster` 记录两张 alpha 的绘制以及低标定质量时的清零。在实例仍打开的逐帧处理函数中插入下例，汇总 P95 时使用每次相减后的数值。

```python
from time import perf_counter

start = perf_counter()
result = detector.process_projected(frame, frame_id, 0., priors=target, parent_priors=parent)
wall_ms = (perf_counter() - start) * 1000
core_without_raster_ms = wall_ms - result.timings_ms["protection_raster"]
```

`endpoints` 使用原图像素坐标 `(x, y)`，`widths` 是两端处的完整白线宽度，单位为像素。父线提供定位证据，只有 `priors` 指定的子段产生保护区域。将 ROI 的 `protection_alpha` 放回 `bbox=(x0,y0,x1,y1)`（右下边界不含），与同帧的完整前景 alpha 逐像素取最大值后交给渲染器。

如果上游提供相机标定，可在开播前用 `detector.freeze_widths(fallback_widths=match_widths)` 冻结本场已知线宽，逐帧调用 `detector.process(frame, frame_id, pts_ms, K=K, w2c=w2c, parent_segments_world=parents, segments_world=targets)`。两组地面端点按中线、左禁区前沿、右禁区前沿排列，每组形状为 `(3,2,2)`。也可用 `world_to_image=H` 替换内外参。目标离屏时对应结果保留 ID，`bbox` 和 `protection_alpha` 均为 `None`。

直播部署时同时记录完整墙钟和扣除栅格化后的单次调用时间，按可见线数分别计算 P95。RTX 4090 在 1080p、30 Hz、单调用线程、无外部遮挡掩码的 104 张图混合回放中，双线净耗时 P95 为 9.53 ms，含两张 alpha 的完整返回为 14.94 ms。其他进程的 GPU 负载和同步并发会改变实际耗时。
