# GPU 并行白线定位

手写 `cuda_parallel` 在可选扩展中。从仓库根执行 `python -m pip install ./core ./extras`。仅部署核心时选择 `torch_parallel`。

`cuda_parallel` 是可选的实时父线定位后端。CPU 默认路径 `opencv` 和两个 STD-LSD 路径 `cuda`、`cuda_optimized` 可以继续独立选择。

同一定位算法也提供 PyTorch 内置算子后端 `torch_parallel`。[接口与五路复测](TORCH_PARALLEL_LINE.md)

```python
from white_line import FullLineSegmenter

core = FullLineSegmenter(
    processing_mode="independent",
    observer_workers=1,
    independent_workers=0,
    observer_options={"lsd_backend": "cuda_parallel"},
)
core.start_observers()
# 继续同步调用 core.process_projected(...)，用完调用 core.close()。
```

需要 NVIDIA CUDA 驱动、CUDA 版 PyTorch 和 NVRTC。启动时准备 GPU 内核。调用方仍提供 BGR 帧、投影端点和投影宽度，可提供原图坐标系的遮挡 mask。检测器每次只读本帧，回读少量位置、方向和证据统计后同步返回。直播定位和宽度预热分开，宽度预热使用 CPU LSD。最终保护区域使用已有子段修正与合成接口。

CUDA 把可见父线分成最多 160 个法向剖面。每个剖面并行计算亮条带与两侧背景的响应，要求两侧都有证据，屏蔽画外和遮挡像素。响应容许有限的表观宽度变化。每条父线并行评估 1089 个端点法向偏移组合，并根据跨段覆盖选出连贯的中心线，使用亚像素峰值和三次稳健加权拟合精修。短跨度、低支持或相距明显且近似同分的候选会降低可用性。缺少可用观测时，独立模式使用外部投影。定位用到的表观宽度不会写回投影线宽。

直接取父线观测时，调用 `white_line.parallel_line.observe_parallel_parents(frame, priors, prepared=context)`。`priors` 是 `LineGeometry` 或 `None` 的列表，`context` 由 `white_line.observation_preprocessing.prepare_local_observation_frame(frame, occlusion_mask=mask)` 构造。结果槽位和输入对应，`geometry` 为空时表示图像证据不足。该函数只输出定位与置信度，子段修正和保护输出由上层处理。

搜索和证据参数使用 `search_radius_px`、`max_angle_deg`、`min_contrast`、`min_sample_span_px`、`min_support`、`sample_spacing_px` 和 `max_pair_width_px`。LSD 分块、线段长度和配对门限不参与这个后端。计时依据同步调用的墙钟时间，包含 CPU 检查与 ROI 准备、数据传输、GPU 计算、同步回读和子段修正。

从源码目录复跑四路对照。默认使用原阻塞 CUDA 回放归档核对所有输入指纹。

```powershell
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --methods cpu cuda cuda_optimized cuda_parallel --output outputs/cuda_parallel_replay
```

实拍指标表示相对 CPU 版的定位差异。90 张合成帧另外对其场景生成时的物理线真值评分，真值只用于计时结束后的评估。相机参数估计、解码、保护 alpha 栅格化和广告渲染在测速边界之外。测试使用一个调用线程并清除计时前的 GPU 工作。

## RTX 4090 四路回放

387 帧与历史归档逐帧核对。优化 STD-LSD 和两条旧路径对可用定位仍给出相同的几何。GPU 并行定位在 534 个 CPU 有效父线槽位中全部给出观测，并在一张派生遮挡帧额外接受一个 CPU 拒绝的拟合。没有人工真值确认这个额外拟合。该帧的子段端点相对 CPU 的最大法向偏差为 1.86 px。

| 样本 | CPU P95 | 原 CUDA P95 | 优化 CUDA P95 | 并行 CUDA P95 |
|---|---:|---:|---:|---:|
| 全部 387 帧 | 13.20 ms | 114.85 ms | 40.05 ms | 4.90 ms |
| 80 张 TS-WorldCup 实拍 | 5.64 ms | 13.95 ms | 12.18 ms | 1.14 ms |
| 7 张困难原图 | 6.87 ms | 33.34 ms | 28.78 ms | 1.21 ms |
| 49 张派生遮挡 | 7.07 ms | 35.14 ms | 31.87 ms | 1.53 ms |
| 9 张合成三线遮挡 | 14.60 ms | 96.33 ms | 42.68 ms | 5.12 ms |

并行路径最慢 7.45 ms，387 张全部低于 10 ms。其中 297 张单父线帧的 P95 为 1.45 ms，90 张三父线合成帧的 P95 为 6.13 ms。该归档没有双父线帧。

| 并行版子段定位 | 比较参考 | 最大端点法向偏差 P95 | 角度偏差 P95 |
|---|---|---:|---:|
| TS-WorldCup | CPU STD-LSD | 0.29 px | 0.057° |
| 7 张困难原图 | CPU STD-LSD | 0.28 px | 0.042° |
| 派生遮挡 | CPU STD-LSD | 1.84 px | 0.078° |
| 全部合成 | 独立生成真值 | 0.028 px | 0.0051° |

全部合成帧中 CPU 的独立真值子段误差 P95 为 0.154 px、0.0099°。真实草皮破损和无前景真值的实拍，以两套算法的差异衡量。

进程 CPU 时间单独用预加载窗口复测。每轮连续回放同一子集四次，四路交替顺序共三轮，减小 Windows 短时间计数粒度的影响。下表取三轮平均。

| 样本 | CPU 版 CPU/帧 | 原 CUDA CPU/帧 | 优化 CUDA CPU/帧 | 并行 CUDA CPU/帧 |
|---|---:|---:|---:|---:|
| 实拍 80 帧 | 4.41 ms | 4.25 ms | 4.23 ms | 0.65 ms |
| 派生遮挡 49 帧 | 4.94 ms | 7.57 ms | 8.24 ms | 0.56 ms |
| 合成三线遮挡 9 帧 | 13.31 ms | 11.14 ms | 8.54 ms | 2.46 ms |

```powershell
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --methods cpu cuda cuda_optimized cuda_parallel --mode cpu-window --suites real --cpu-window-passes 4 --output outputs/cuda_parallel_cpu_real_replay
python scripts/benchmarks/benchmark_cuda_lsd_optimized.py --methods cpu cuda cuda_optimized cuda_parallel --mode cpu-window --suites derived synthetic --cpu-window-occluded-only --cpu-window-passes 4 --output outputs/cuda_parallel_cpu_occlusion_replay
```
