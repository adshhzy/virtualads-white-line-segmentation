# 白线定位与子段保护

将本目录整体复制到目标机，执行 `python -m pip install .`。也可以直接将 `white_line/` 复制进应用包。运行要求 Python 3.10+、NumPy 和 OpenCV。使用 `torch_parallel` 时，另行安装与目标 NVIDIA 驱动匹配的 CUDA 版 PyTorch。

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
                       observer_options={"lsd_backend": "opencv"}) as detector:
    detector.start_observers(frame_shape=frame.shape)
    result = detector.process_projected(frame, 1, 0.0, priors=target, parent_priors=parent)
    for r in result.regions:
        print(r.region_id, r.status, r.bbox)
```

`endpoints` 使用原图像素坐标 `(x, y)`，`widths` 是两端处的完整白线宽度，单位为像素。父线提供定位证据，只有 `priors` 指定的子段产生保护区域。将 ROI 的 `protection_alpha` 放回 `bbox=(x0,y0,x1,y1)`（右下边界不含），与同帧的完整前景 alpha 逐像素取最大值后交给渲染器。

如果上游提供相机标定，可在开播前用 `detector.freeze_widths(fallback_widths=match_widths)` 冻结本场已知线宽，逐帧调用 `detector.process(frame, frame_id, pts_ms, K=K, w2c=w2c, parent_segments_world=parents, segments_world=targets)`。两组地面端点按中线、左禁区前沿、右禁区前沿排列，每组形状为 `(3,2,2)`。也可用 `world_to_image=H` 替换内外参。目标离屏时对应结果保留 ID，`bbox` 和 `protection_alpha` 均为 `None`。

将 `lsd_backend` 改为 `"torch_parallel"` 即可使用原生 PyTorch 定位。每个视频流复用一个实例，开播前调用一次 `start_observers`。独立模式逐帧定位；需要时序平滑且前置线程会乱序返回时，使用 `SynchronousOrderedSegmenter` 包装器，在任务分发前分配连续的 `input_seq`，调用者同步取得本帧结果。
