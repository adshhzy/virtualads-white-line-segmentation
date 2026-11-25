# 运行包、实验代码、示例与测试的目录整理

本文记录实验与测试首次拆分时的目录。当前可直接合入的运行包已进一步收敛为 `core/white_line/`，安装、复制和引用方式以 [当前目录说明](REPOSITORY_STRUCTURE.md) 为准。

本次整理将开发实现从部署包中分开，并将测试按功能归类。业务核心导入、检测参数、同步调用方式、返回类型和广告保护语义保持不变。原始资料、冻结基线和已发布实验报告不改写。

整体目录见 [REPOSITORY_STRUCTURE.md](REPOSITORY_STRUCTURE.md)。机器可读的新旧文件与模块映射见 [module_paths.json](module_paths.json)，包含本次 13 个实验实现、1 个业务示例和 63 个既有测试文件的迁移。此前的 41 条 CLI 迁移记录仍在 [script_paths.json](script_paths.json)，另增加示例迁移记录。

## 目录边界与部署

| 目录 | 职责 | 是否进入部署 wheel |
|---|---|---|
| `white_line/` | 对外接口、检测与几何、同步并发、保护和兼容运行路径 | 是 |
| `experiments/benchmarks/` | 可复用基础耗时评测实现 | 否，仅源码 checkout |
| `experiments/evaluation/` | 比较、回放、效果指标与报告实现 | 否，仅源码 checkout |
| `experiments/data/` | 公开标定数据适配 | 否，仅源码 checkout |
| `experiments/scenes/` | 合成场景和派生帧生成器 | 否，仅源码 checkout |
| `examples/` | 外部投影端点完整业务接入示例 | 否，仅源码 checkout |
| `scripts/` | 按九类职责组织的 CLI、审计、构建与发布工具 | 否，仅源码 checkout |
| `tests/` | 按六类职责组织的回归及冻结夹具 | 否 |

部署安装完整 `white_line` 运行包，不从 `experiments`、示例或测试导入生产依赖。`white_line/profiling.py`、`fixed.py`、`baseline.py` 仍参与实际兼容路径，继续保留；不能只按文件名判断为实验工具并移除。`white_line/baselines/` 和 `legacy/` 保留原始文件字节及来源清单。

业务导入保持：

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter
from white_line.protection_compositing import attach_protection
```

源代码 checkout 可以继续 editable 安装并运行实验；wheel 只安装 `white_line`，不携带开发数据、CLI、示例及文档。新建实验代码应导入下表当前模块。已移出的开发模块不额外保留旧路径转发文件；若外部开发脚本引用旧模块，按映射更新。

## 实验和示例迁移

| 旧文件 | 当前文件 |
|---|---|
| `white_line/benchmark.py` | `experiments/benchmarks/benchmark.py` |
| `white_line/compare.py` | `experiments/evaluation/compare.py` |
| `white_line/evaluate_calibrated.py` | `experiments/evaluation/evaluate_calibrated.py` |
| `white_line/evaluate_full_line.py` | `experiments/evaluation/evaluate_full_line.py` |
| `white_line/evaluate_protection.py` | `experiments/evaluation/evaluate_protection.py` |
| `white_line/evaluate_refined.py` | `experiments/evaluation/evaluate_refined.py` |
| `white_line/evaluate_synthetic.py` | `experiments/evaluation/evaluate_synthetic.py` |
| `white_line/evaluate_video.py` | `experiments/evaluation/evaluate_video.py` |
| `white_line/evaluate_visibility.py` | `experiments/evaluation/evaluate_visibility.py` |
| `white_line/calibrated_data.py` | `experiments/data/calibrated_data.py` |
| `white_line/full_line_scenes.py` | `experiments/scenes/full_line_scenes.py` |
| `white_line/protection_scenes.py` | `experiments/scenes/protection_scenes.py` |
| `white_line/weak_visibility_scene.py` | `experiments/scenes/weak_visibility_scene.py` |
| `scripts/integration/projected_endpoints_demo.py` | `examples/projected_endpoints_demo.py` |

Python 模块名同步变化，例如：

```python
from experiments.evaluation import evaluate_full_line
from experiments.scenes.full_line_scenes import iter_full_line_sequence
from examples.projected_endpoints_demo import create_processor
```

这些导入用于开发和验证。业务继续从 `white_line` 运行包建立自己的适配层。完整模块映射在 `module_paths.json` 的 `modules` 字段中；`paths` 字段对应文件位置。

既有评测 CLI 仍从 `scripts/` 的功能目录运行，例如 `scripts/evaluation/run_full_line_compare.py`。完整业务示例改为：

```text
python examples/projected_endpoints_demo.py --output outputs/projected_endpoints_after_layout
python -m examples.projected_endpoints_demo --help
```

外部端点、线宽、两模式同步切换及广告合成合同见 [PROJECTED_ENDPOINTS_INTEGRATION.md](PROJECTED_ENDPOINTS_INTEGRATION.md)。示例功能未因路径变化而改成新的运行 API。

## 测试分类与命令

63 个既有测试文件按职责迁移，冻结 `tests/fixtures/` 不参与重写：

| 分类目录 | 迁移文件数 | 覆盖范围 |
|---|---:|---|
| `tests/detection/` | 11 | LSD、采样、局部证据、观察预处理、原生检测 |
| `tests/geometry/` | 9 | 投影、宽度、几何缓存、滤波和保护栅格 |
| `tests/concurrency/` | 8 | 线程、进程、排序、调度与共享资源 |
| `tests/integration/` | 11 | 完整接口、合成、渲染输入及接入示例 |
| `tests/evaluation/` | 18 | 评测实现、数据、场景、基准与 CLI |
| `tests/compatibility/` | 6 | 原检测器、旧可见像素路径与冻结基线 |

测试现在是显式包层级，统一从仓库根执行：

```text
python -m unittest discover -s tests -t . -v
python -m unittest discover -s tests/concurrency -t . -v
python -m unittest tests.integration.test_projected_endpoints_demo -v
python scripts/development/run_native_tests.py
```

`-t .` 确保跨测试引用使用同一完整包名。旧的 `tests.test_full_line` 等开发导入改成相应分类模块，例如 `tests.integration.test_full_line`；完整映射也在 `module_paths.json` 中。此分类不改变测试方法的业务含义，也不把历史夹具替换为当前实现。更多分类说明见 [tests/README.md](../tests/README.md)。

## 生成缓存与历史资料

生成的旧 `build/` 目录归档到本地 `outputs/code_cleanup_generated/build_before/`；源码、脚本和测试范围内的 `__pycache__` / `.pyc` 缓存归档到 `outputs/code_cleanup_generated/source_caches/`，使源码目录清爽并保留回退能力。归档不等于释放磁盘空间；之后运行 Python 仍会正常生成缓存。

editable 安装元数据通过当前环境重新执行安装刷新，不把 `egg-info` 误当业务源码删除。原始 `data/`、已发布 `outputs/`、冻结基线与测试夹具、可选 `_native_bin` 构建及工具链缓存均保留。这些范围不按名字批量清理，也不把历史来源 SHA 更新为新目录的 SHA。

历史报告中出现旧脚本、实验模块或测试路径，表示当时实际执行的布局。严格重建历史实验应使用对应标签或保存的源码快照；当前代码重跑使用新路径并生成新的来源记录，不能冒用旧报告的输入/源码指纹或耗时。历史说明中的当时验证命令明确标注为历史布局，面向 main 的接入和复现命令已经更新。

## 验收

从当前源码根执行：

```text
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests -t . -v
python scripts/development/run_native_tests.py
python examples/projected_endpoints_demo.py --help
python -m examples.projected_endpoints_demo --help
python scripts/evaluation/run_full_line_compare.py --help
python scripts/benchmarks/benchmark_independent_latency.py --help
python scripts/release/collect_repository_artifacts.py --check
```

结构验证还应检查部署 wheel 不含 `experiments`、`examples`、`scripts` 或测试，并在仓库之外验证 `white_line.full_line` 等公开接口可导入。兼容运行模块、冻结源码、原始七图、参数及历史精选证据继续保留。路径整理本身不提供新的性能结论；既有计时数据仍属于各自记录的源码和运行环境。

本次 [部署包检查记录](../outputs/code_cleanup_release/wheel_check.json) 核对 wheel 文件清单，并在独立解压目录使用隔离解释器实际执行了一帧 `process_projected()`；实验包未被导入。该检查用于确认运行依赖完整，不将实验工具混入部署包。

本次交付的[完整验证记录](../outputs/code_cleanup_release/validation.json)确认：

- 剩余 144 个运行包文件与整理前字节一致，三个冻结测试 fixture 也未改写。
- 原有 612 项测试保留，新增两项旧/新源码布局的基线隔离与迁移门控测试；[普通回归](../outputs/code_cleanup_release/python_tests.txt)和[原生预加载回归](../outputs/code_cleanup_release/native_tests.txt)各通过 614 项。
- 40 个 Python CLI 的文件/模块两种入口共 [80 项检查](../outputs/code_cleanup_release/cli_check.json)全部通过。
- 迁移后的 Python/原生示例各处理 36 帧，两种模式切换、逐帧几何/状态/ROI/宽度与整理前一致，合计 72 对审阅 PNG 字节相同。可查看[当前示例](../outputs/code_cleanup_release/example_python/index.html)、[Python 报告](../outputs/code_cleanup_release/example_python/report.json)及[原生报告](../outputs/code_cleanup_release/example_native/report.json)。这些运行验证接入合同，不作为性能测量。
