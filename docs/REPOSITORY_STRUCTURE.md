# 代码库结构与脚本入口

业务接入使用 `white_line/` 中的 Python API；效果回放、性能测量、数据准备和发布工具集中到 `scripts/` 的功能子目录。此次调整不改变分割算法、处理模式、公开核心导入路径或结果类型。

## 目录职责

```text
white_line_segmentation/
├── white_line/                核心 Python 包
│   ├── full_line.py           标定、全父线观察、固定线宽与子段保护主入口
│   ├── synchronous_ordering.py 多线程同步调用与两种处理模式
│   ├── block_lsd.py           分块 LSD、采样与鲁棒加权 SVD
│   ├── independent_process.py 独立逐帧进程资源
│   ├── parallel_observation.py 父线/块组观察并行
│   ├── protection*.py         保护 alpha 和合成适配
│   ├── baselines/             冻结历史版本及来源清单
│   └── legacy/                用户原始附件
├── scripts/
│   ├── evaluation/            原图/合成/视频回放和多版本效果对照
│   ├── benchmarks/            静态、实时、乱序与并发耗时测量
│   ├── data/                  下载、适配公开标定数据及准备清单
│   ├── visualization/         原图、mask、广告合成的拼图和局部展示
│   ├── audits/                来源、产物、像素、工作量和指标一致性审计
│   ├── integration/           真实渲染器和 CPU/GPU 流水线接入检查
│   ├── diagnostics/           时序问题与细分耗时诊断
│   ├── development/           可选原生内核构建及原生预加载回归入口
│   └── release/               报告发布、来源修正和精选产物收集
├── tests/                     回归测试与固定参考夹具
├── configs/                   检测、跟踪和实验参数
├── data/                      原始附件、七图、标定清单及本地数据缓存
├── docs/                      接口、设计、实验结果与历史说明
├── outputs/                   本地实验与按文档链接精选发布的证据
├── .github/workflows/         Windows 回退和 Linux 原生 CI
├── pyproject.toml             包构建、依赖与安装配置
└── README.md                  快速开始和当前版本说明
```

`white_line/evaluate_*.py`、场景生成器和评测辅助函数仍是可导入的实现模块；命令行入口按用途归入 `scripts/`。`tests/fixtures/`、`white_line/baselines/` 和 `white_line/legacy/` 的参考实现不参与这次移位。

## 如何运行

先在仓库根目录安装本地包：

```text
python -m pip install -e ".[visual-report]"
```

以下命令均从仓库根目录执行，`python` 替换为业务虚拟环境的解释器。显式相对输入/输出参数继续按当前工作目录解释，每次比较使用新的输出目录。

| 任务 | 当前入口 |
|---|---|
| 原始 ADV / 修复 ADV / STD 七图对照 | `python scripts/evaluation/run_compare.py --help` |
| 标定全图到子段保护的版本对照 | `python scripts/evaluation/run_full_line_compare.py --help` |
| 位置观察与不确定性跟踪消融 | `python scripts/evaluation/run_refined_compare.py --help` |
| 独立逐帧单/双线及并发耗时 | `python scripts/benchmarks/benchmark_independent_latency.py --help` |
| 有序/独立模式与乱序同步调用 | `python scripts/benchmarks/benchmark_synchronous_ordering.py --help` |
| 公开标定样本准备 | `python scripts/data/prepare_calibrated_samples.py --help` |
| 原图、条带与可见 mask 拼图 | `python scripts/visualization/run_sample_panels.py --help` |
| 独立模式同输入和完整耗时审计 | `python scripts/audits/audit_independent_latency.py --help` |
| 实际全线保护渲染接入 | `python scripts/integration/check_full_line_renderer.py --help` |
| 编译可选原生内核 | `python scripts/development/build_native_lsd.py --help` |
| 原生预加载回归 | `python scripts/development/run_native_tests.py` |
| 更新精选发布产物清单 | `python scripts/release/collect_repository_artifacts.py` |

直接脚本和模块入口均可使用，例如：

```text
python scripts/evaluation/run_full_line_compare.py --output outputs/full_line_trial
python -m scripts.evaluation.run_full_line_compare --output outputs/full_line_trial_module
```

普通单元测试仍使用：

```text
python -m unittest discover -s tests -v
```

上述工具依赖源码 checkout 的数据和文档，安装后的 wheel 只提供 `white_line` 核心包。可视化需要 Pillow 和可用字体；真实 GPU 渲染检查另需业务的 `virtualads` 环境，具体条件见对应功能文档。原生内核需显式构建，移位后不会在直播调用中自动编译。

## 接入与历史边界

核心导入保持原有路径：

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter
from white_line.protection_compositing import attach_protection
```

新建业务代码继续使用这些接口；不用从工具脚本导入业务核心。性能配置见[块组与诊断说明](TILE_GROUPS.md)，模式和调用生命周期见[双模式接口](PROCESSING_MODES.md)。

历史标签、冻结包及已经发布的 `outputs/` 报告不改写路径、来源 SHA 或计时数据。它们记录的是当时实际执行的源代码，报告中出现旧脚本路径属于原始证据。严格重建旧实验时使用对应 Git 标签或报告指定的源快照；当前文档中的命令使用新入口，重新运行产生新的来源指纹，不冒用历史结果。此前已经保存的历史快照和运行副本仍按自己的原有目录布局校验。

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

## 外部投影接入交接

- [AGENT.md](../AGENT.md) 是 coding agent 融合任务的阅读入口，[AGENTS.md](../AGENTS.md) 转到该说明。
- [PROJECTED_ENDPOINTS_INTEGRATION.md](PROJECTED_ENDPOINTS_INTEGRATION.md) 定义输入/返回、同步并发、模式切换、错误和合成合同。
- [projected_endpoints_demo.py](../scripts/integration/projected_endpoints_demo.py) 提供外部端点/线宽 → 分割 → 参考广告合成的完整可运行示例。
- [test_projected_endpoints_demo.py](../tests/test_projected_endpoints_demo.py) 验证该接入边界。

这些文件不改变核心算法或冻结基线；部署业务导入仍来自 `white_line`，示例脚本用于阅读、运行和适配，不成为新增运行库依赖。
