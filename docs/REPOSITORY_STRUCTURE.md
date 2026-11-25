# 代码库结构与脚本入口

生产运行包位于 `core/white_line/`，包名仍为 `white_line`。旧算法、历史基线、实验、开发工具和测试在源码仓库中独立维护。

## 目录职责

```text
white_line_segmentation/
├── core/                     可独立 pip 安装的工程，包括 README 和 pyproject.toml
│   └── white_line/           部署时也可直接复制这个 Python 包
│       ├── full_line.py           父线观察、有限子段保护主入口
│       ├── synchronous_ordering.py 多线程同步调用和模式切换
│       ├── block_lsd.py           CPU LSD、采样、稳健加权 SVD
│       ├── _torch_parallel*.py     原生 PyTorch 探针、投票和拟合
│       └── protection*.py         ROI alpha 与广告合成适配
├── extras/                    单独安装的手写 CUDA、C 后端、进程池和许可证
├── white_line/                源码仓库的兼容入口与历史实现
│   ├── fixed.py / profiling.py / baseline.py
│   │                         旧检测器及其评测入口依赖
│   ├── baselines/             冻结历史实现，保留原字节
│   └── legacy/                原始附件，保留原字节
├── experiments/               可导入的实验实现，仅源码 checkout
│   ├── benchmarks/            基础评测逻辑
│   ├── evaluation/            版本比较、指标与各类回放实现
│   ├── data/                  公开标定数据适配
│   └── scenes/                合成场景与照片派生输入
├── examples/                  完整业务接入示例
│   └── projected_endpoints_demo.py
├── scripts/                   CLI、审计、构建与发布工具
│   ├── evaluation/            回放与效果对照入口
│   ├── benchmarks/            耗时、并发和完整延迟测量
│   ├── data/                  下载与数据准备入口
│   ├── visualization/         拼图和局部展示
│   ├── audits/                来源、像素、工作量与指标审计
│   ├── integration/           真实 renderer/流水线接入检查
│   ├── diagnostics/           时序与耗时诊断
│   ├── development/           可选原生构建与测试入口
│   └── release/               报告发布与精选产物清单
├── tests/                     可递归发现的测试包
│   ├── detection/             检测、预处理与原生观察
│   ├── geometry/              投影、宽度与几何缓存
│   ├── concurrency/           进程、线程、重排及并发资源
│   ├── integration/           对外接口、广告合成与端到端合同
│   ├── evaluation/            实验实现、CLI 和场景生成器
│   ├── compatibility/         基线、旧检测器和 tracker 兼容
│   └── fixtures/              冻结参考夹具，保留原字节
├── configs/ / data/           参数、七图与标定资料
├── docs/                      接口、设计、迁移及结果说明
├── outputs/                   本地实验与精选历史证据
├── AGENT.md / AGENTS.md        coding agent 交接与发现入口
├── pyproject.toml             只打包 core/white_line 的构建配置
└── README.md                  快速开始和当前版本说明
```

`white_line/` 源码入口让现有实验和基线沿用旧的 Python 导入路径。主业务入口共享 `core/white_line/` 的实现。此前实验与测试的移动记录见 [module_paths.json](module_paths.json) 和 [CODE_LAYOUT_MIGRATION.md](CODE_LAYOUT_MIGRATION.md)。

## 如何运行

先在源码仓库根目录安装本地包：

```text
python -m pip install -e ".[legacy-integration,visual-report]"
```

`python` 替换为业务虚拟环境解释器。相对输入/输出仍按当前工作目录解释；每次回放选择新的输出目录。

| 任务 | 当前入口 |
|---|---|
| 外部投影端点完整接入示例 | `python examples/projected_endpoints_demo.py --help` |
| 原始 ADV / 修复 ADV / STD 七图对照 | `python scripts/evaluation/run_compare.py --help` |
| 全图到子段保护的版本对照 | `python scripts/evaluation/run_full_line_compare.py --help` |
| 定位与不确定性跟踪消融 | `python scripts/evaluation/run_refined_compare.py --help` |
| 独立模式单/双/三线及并发耗时 | `python scripts/benchmarks/benchmark_independent_latency.py --help` |
| 有序与独立模式同步调用测量 | `python scripts/benchmarks/benchmark_synchronous_ordering.py --help` |
| 公开标定样本准备 | `python scripts/data/prepare_calibrated_samples.py --help` |
| 原图与 mask 拼图 | `python scripts/visualization/run_sample_panels.py --help` |
| 实际全线保护渲染检查 | `python scripts/integration/check_full_line_renderer.py --help` |
| 编译可选原生内核 | `python scripts/development/build_native_lsd.py --help` |
| 原生预加载回归 | `python scripts/development/run_native_tests.py` |
| 更新精选发布产物清单 | `python scripts/release/collect_repository_artifacts.py` |

直接脚本和模块入口均可使用：

```text
python examples/projected_endpoints_demo.py --output outputs/projected_endpoints_new
python -m examples.projected_endpoints_demo --output outputs/projected_endpoints_module
python scripts/evaluation/run_full_line_compare.py --output outputs/full_line_trial
```

测试有明确包层级，统一从仓库根发现：

```text
python -m unittest discover -s tests -t . -v
python -m unittest tests.integration.test_projected_endpoints_demo -v
```

`-t .` 将仓库根作为测试导入根，避免分类目录造成同名导入或相对依赖不一致。分类测试可使用完整模块名，不依赖已移除的 `tests.test_*` 旧路径。

部署核心用 `python -m pip install ./core`，只含 `core/white_line/` 的 Python 模块。CPU 路径依赖 NumPy 和 OpenCV，原生 PyTorch 路径另需 CUDA 版 PyTorch。需要手写后端或多进程的系统用 `python -m pip install ./core ./extras`。两个 wheel 在同一个 Python 环境的 `white_line` 包内安装互不重叠的文件。旧可见性接口和 `profile`/`hybrid` 观察可从源码 checkout 使用。

## 接入与历史边界

在主系统中，将 `core/white_line/` 整体复制为 `main_app/white_line/` 后，按主系统包名导入：

```python
from main_app.white_line import (
    FullLineSegmenter, SynchronousOrderedSegmenter, attach_protection,
)
```

安装 wheel 或复制到 Python 导入根目录时，也可以继续使用原路径：

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter
from white_line.protection_compositing import attach_protection
```

复制时仅取必要源码，`__pycache__/` 可忽略。显式构建原生后端后，在同一包目录保留 `_native_bin/manifest.json` 和对应平台、CPU 的库文件。Windows 的进程资源从带 `if __name__ == "__main__":` 的入口启动。输入端点、ROI 结果和合成示例见 [PROJECTED_ENDPOINTS_INTEGRATION.md](PROJECTED_ENDPOINTS_INTEGRATION.md)，性能配置见 [TILE_GROUPS.md](TILE_GROUPS.md)。

历史标签、冻结包及已发布 `outputs/` 不改写路径、来源 SHA 或计时数据。严格重建旧实验使用对应标签或来源快照；当前路径重新运行产生新的来源指纹，不冒用历史结果。

## 旧脚本迁移表

旧入口已移动，不额外保留根目录转发脚本。更新本地启动命令和工具导入时，按下表替换；机器可读映射为 [script_paths.json](script_paths.json)。工具的模块导入使用新路径，例如 `scripts.benchmarks.benchmark_realtime`。

| 原路径 | 当前路径 |
|---|---|
| `compare_visibility_runs.py` | `scripts/audits/compare_visibility_runs.py` |
| `render_visibility_focus.py` | `scripts/visualization/render_visibility_focus.py` |
| `run_benchmark.ps1` | `scripts/benchmarks/run_benchmark.ps1` |
| `run_benchmark.py` | `scripts/benchmarks/run_benchmark.py` |
| `run_calibrated_demo.py` | `scripts/evaluation/run_calibrated_demo.py` |
| `run_compare.py` | `scripts/evaluation/run_compare.py` |
| `run_full_line_compare.py` | `scripts/evaluation/run_full_line_compare.py` |
| `run_protection_compare.py` | `scripts/evaluation/run_protection_compare.py` |
| `run_refined_compare.py` | `scripts/evaluation/run_refined_compare.py` |
| `run_sample_panels.py` | `scripts/visualization/run_sample_panels.py` |
| `run_synthetic.py` | `scripts/evaluation/run_synthetic.py` |
| `run_video.py` | `scripts/evaluation/run_video.py` |
| `run_visibility_compare.py` | `scripts/evaluation/run_visibility_compare.py` |
| `run_visibility_stress.py` | `scripts/evaluation/run_visibility_stress.py` |
| `run_weak_holdout.py` | `scripts/evaluation/run_weak_holdout.py` |
| `scripts/audit_calibrated_artifacts.py` | `scripts/audits/audit_calibrated_artifacts.py` |
| `scripts/audit_full_line_artifacts.py` | `scripts/audits/audit_full_line_artifacts.py` |
| `scripts/audit_independent_latency.py` | `scripts/audits/audit_independent_latency.py` |
| `scripts/audit_processing_modes.py` | `scripts/audits/audit_processing_modes.py` |
| `scripts/audit_protection_artifacts.py` | `scripts/audits/audit_protection_artifacts.py` |
| `scripts/audit_refined_artifacts.py` | `scripts/audits/audit_refined_artifacts.py` |
| `scripts/audit_visibility_release.py` | `scripts/audits/audit_visibility_release.py` |
| `scripts/audit_width_warmup.py` | `scripts/audits/audit_width_warmup.py` |
| `scripts/benchmark_independent_latency.py` | `scripts/benchmarks/benchmark_independent_latency.py` |
| `scripts/benchmark_realtime.py` | `scripts/benchmarks/benchmark_realtime.py` |
| `scripts/benchmark_synchronous_ordering.py` | `scripts/benchmarks/benchmark_synchronous_ordering.py` |
| `scripts/build_native_lsd.py` | `scripts/development/build_native_lsd.py` |
| `scripts/check_full_line_renderer.py` | `scripts/integration/check_full_line_renderer.py` |
| `scripts/check_protection_renderer.py` | `scripts/integration/check_protection_renderer.py` |
| `scripts/check_realtime_pipeline.py` | `scripts/integration/check_realtime_pipeline.py` |
| `scripts/check_realtime_renderer.py` | `scripts/integration/check_realtime_renderer.py` |
| `scripts/check_refined_e2e.py` | `scripts/integration/check_refined_e2e.py` |
| `scripts/collect_repository_artifacts.py` | `scripts/release/collect_repository_artifacts.py` |
| `scripts/correct_protection_report_provenance.py` | `scripts/release/correct_protection_report_provenance.py` |
| `scripts/diagnose_calibrated_temporal.py` | `scripts/diagnostics/diagnose_calibrated_temporal.py` |
| `scripts/prepare_calibrated_samples.py` | `scripts/data/prepare_calibrated_samples.py` |
| `scripts/prepare_public_holdout.py` | `scripts/data/prepare_public_holdout.py` |
| `scripts/probe_refined_timing.py` | `scripts/diagnostics/probe_refined_timing.py` |
| `scripts/publish_refined_report.py` | `scripts/release/publish_refined_report.py` |
| `scripts/render_protection_focus.py` | `scripts/visualization/render_protection_focus.py` |
| `scripts/run_native_tests.py` | `scripts/development/run_native_tests.py` |
| `scripts/integration/projected_endpoints_demo.py` | `examples/projected_endpoints_demo.py` |

## 外部投影接入交接

- [AGENT.md](../AGENT.md) 是 coding agent 融合任务的阅读入口，[AGENTS.md](../AGENTS.md) 转到该说明。
- [PROJECTED_ENDPOINTS_INTEGRATION.md](PROJECTED_ENDPOINTS_INTEGRATION.md) 定义输入/返回、同步并发、模式切换、错误和合成合同。
- [projected_endpoints_demo.py](../examples/projected_endpoints_demo.py) 提供外部端点/线宽 → 分割 → 参考广告合成的完整可运行示例。
- [test_projected_endpoints_demo.py](../tests/integration/test_projected_endpoints_demo.py) 验证该接入边界。

这些文件不改变核心算法或冻结基线；部署业务导入仍来自 `white_line`，示例脚本用于阅读、运行和适配，不成为新增运行库依赖。
