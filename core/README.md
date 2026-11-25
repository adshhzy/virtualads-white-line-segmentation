# 白线定位与子段保护

将本目录整体复制到目标机，执行 `python -m pip install .`。也可以直接将 `white_line/` 复制进应用包。运行要求 Python 3.10+、NumPy 和 OpenCV。使用 `torch_parallel` 时，另行安装与目标 NVIDIA 驱动匹配的 CUDA 版 PyTorch。

以下示例可直接运行，以 OpenCV 为默认后端。直播接入时将示例图像、端点和线宽替换成上游的逐帧输出即可。

```python
import numpy as np
from white_line import FullLineSegmenter

frame = np.full((240, 320, 3), (32, 96, 42), dtype=np.uint8)
frame[:, 158:163] = 225
parent = {"center_midline": {"endpoints": [[159, 8], [159, 232]], "widths": [5, 5]}}
target = {"center_midline": {"endpoints": [[159, 80], [159, 160]], "widths": [5, 5]}}

with FullLineSegmenter(processing_mode="independent", estimate_motion=False,
                       observer_options={"lsd_backend": "opencv"}) as detector:
    detector.start_observers(frame_shape=frame.shape)
    result = detector.process_projected(frame, 1, 0.0, priors=target, parent_priors=parent)
    region = next(r for r in result.regions if r.protection_alpha is not None)
    print(region.bbox, region.protection_alpha.shape)
```

`endpoints` 使用原图像素坐标 `(x, y)`，`widths` 是两端处的完整白线宽度，单位为像素。父线提供定位证据，只有 `priors` 指定的子段产生保护区域。将 ROI 的 `protection_alpha` 放回 `bbox=(x0,y0,x1,y1)`（右下边界不含），与同帧的完整前景 alpha 逐像素取最大值后交给渲染器。

将 `lsd_backend` 改为 `"torch_parallel"` 即可使用原生 PyTorch 定位。每个视频流复用一个实例，开播前调用一次 `start_observers`。独立模式逐帧定位；需要时序平滑且前置线程会乱序返回时，使用 `SynchronousOrderedSegmenter` 包装器，在任务分发前分配连续的 `input_seq`，调用者同步取得本帧结果。
