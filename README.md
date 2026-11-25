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

每个独立镜头流复用同一实例。默认使用 OpenCV。外部端点通过 `process_projected()` 传入，`processing_mode="independent"` 启用逐帧模式。需要平滑且到达顺序有抖动时，用同步包装器按 `input_seq` 重排。[可运行的核心示例](core/README.md) · [投影接口及完整示例](docs/PROJECTED_ENDPOINTS_INTEGRATION.md) · [Coding agent 接入说明](AGENT.md)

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
