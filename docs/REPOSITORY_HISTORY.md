# 仓库历史与复现

本仓库于 2026-10-25 将 `virtualAds/white_line_segmentation` 子项目整理为独立仓库。整理前没有可供迁移的原生 Git 提交历史；本次根据现存原始附件、冻结快照和当前源码分阶段导入。提交日期表示这次导入发生的时间，冻结清单和历史报告中的日期表示原实验或快照的时间，两者不应混用。

## 版本节点

| 标签 | 保留内容 | main 中的对应路径 |
|---|---|---|
| `baseline-original` | 用户提供的原始检测和集成代码、七张 ROI 及来源记录 | `white_line/legacy/`、`data/source/`、`data/samples/`、`docs/provenance.json` |
| `baseline-stage12` | 修复版检测、性能拆分、运动补偿和时序跟踪；窄几何条带硬裁剪的可见 mask | `white_line/baselines/stage12/` |
| `baseline-soft-v2` | 扩展搜索区、几何软约束、稳健背景估计和运动对齐像素融合；弱线恢复前的版本 | `white_line/baselines/soft_v2/` |
| `weak-line-v3` | 弱线结构支持、门槛校准、跨帧弱证据确认，以及对应测试和报告；标签保持原提交 | `white_line/baselines/weak_v3/`，来源提交见 `SNAPSHOT.json` |
| `continuity-v4` | 默认时序修复与可选弱线背景增强、六方法对照和回归测试 | `white_line/`、`tests/`、`configs/visibility_soft.json`、`configs/visibility_robust_weak.json` |
| `calibrated-roi-v1` | 每帧标定驱动的全图三 ROI、有限业务线段、公开 H 数据适配和回放验证 | `white_line/calibrated_pipeline.py`、`white_line/projected_regions.py`、`data/calibrated_demo/`、`scripts/evaluation/run_calibrated_demo.py` |
| `baseline-calibrated-v1` | 本轮保护改动前的完整 main（35970a4）；七个必要模块另按原字节冻结 | `white_line/baselines/calibrated_v1/` |
| `protection-alpha-v1` | 稳定投影保护、实际广告合成适配、351 帧对照及失败分析 | `white_line/protection.py`、`white_line/protection_compositing.py`、`docs/PROTECTION_ALPHA.md` |
| `full-line-lsd-v1` | 预热冻结世界线宽、全父线分块 LSD/稳健加权 SVD、运动预测保持、有限子段保护与三方对照；原 protection-alpha-v1 另冻结 19 个来源文件 | `white_line/full_line.py`、`white_line/block_lsd.py`、`white_line/width_calibration.py`、`white_line/baselines/protection_v1/`、`docs/FULL_LINE_LSD.md` |
| `full-line-lsd-v1.1` | 修复 Windows CI 临时目录短路径/长路径别名导致的测试误判；算法与 v1 的正式对照逐字节一致，v1 标签保留 | `tests/test_full_line_runner.py` |
| `refined-line-v2` | 剖面/LSD 精修位置观察、带观测不确定性的运动对齐跟踪、预热有效样本比例门控、共享预处理及 CPU 到真实 GPU 合成计时；v1.1 另冻结 22 个来源文件 | `white_line/profile_observation.py`、`white_line/geometry_filter.py`、`white_line/baselines/full_line_v1/`、`docs/REFINED_LINE.md` |
| `realtime-baseline-b509909` | 性能优化前的完整提交 b509909；算法与 refined-line-v2 一致，包含新增公开留出数据验证 | 可用 `scripts/benchmarks/benchmark_realtime.py --create-snapshot` 从 Git 导出并逐 SHA 校验；不会修改包内旧基线 |
| `realtime-v1` | 保持输出的 LSD/剖面优化、逐线投影去重、广告素材输入复用、两帧在途的有界 CPU/GPU 流水线及完整对比 | `white_line/render_inputs.py`、`white_line/ordered_pipeline.py`、`docs/REALTIME_PERFORMANCE.md` |
| `block-lsd-baseline-428e33d` | 分块辅助计算优化前的完整版本，428e33d；含上一轮单模块测速报告 | 从 Git 单独导出快照并校验 SHA，不改写旧包内基线 |
| `block-lsd-v2` | 保持分块、LSD 和输出的无效探针剪枝、坐标临时数组优化；外部运动输入下的单模块比较 | `white_line/block_lsd.py`、`docs/BLOCK_LSD_PERFORMANCE.md` |
| `module-10ms-baseline-f4a0dec` | 完整模块 10 ms 优化前的 f4a0dec，与 block-lsd-v2 为同一提交 | Git 源码快照及 SHA 清单；旧标签保持原位 |
| `module-10ms-v1` | 局部预处理、可选 C 证据内核、共享输入和独立管道的三父线进程观察；明确预启动与逐帧复制/IPC 边界 | `white_line/_native_lsd.c`、`white_line/parallel_observation.py`、`docs/TEN_MS_MODULE.md` |
| `synchronous-ordering-baseline-09b0e51` | 同步乱序接入前的完整 09b0e51，与 module-10ms-v1 为同一提交 | 原白线核心和旧基准保持原始版本 |
| `synchronous-ordering-v1` | 多线程同步调用、三帧内无丢帧重排、源顺序切镜/运动参考校验，以及每调用返回自身结果 | `white_line/synchronous_ordering.py`、`docs/SYNCHRONOUS_ORDERING.md` |
| `independent-frames-v1` | 统一模式参数下的有序平滑与独立逐帧、共享单帧实现、并发资源隔离与空闲模式切换；有序原版本保留为 synchronous-ordering-v1 | `white_line/full_line.py`、`white_line/synchronous_ordering.py`、`docs/PROCESSING_MODES.md` |
| `independent-10ms-baseline-bffc10c` | 独立模式并发延迟优化前的完整 bffc10c，与 independent-frames-v1 同一提交；保留原 TCC 测速构建与同输入记录 | 源码由 Git 快照重建，原二进制仅本地缓存；发布 SHA 构建记录和完整逐帧对照 |
| `independent-latency-v2` | 同步常驻帧进程、共享输入借用和独立输出、严格原生 alpha、等值 SVD/候选/几何优化；单/双线隔离与四调用并发分项计时 | `white_line/independent_process.py`、`scripts/benchmarks/benchmark_independent_latency.py`、`scripts/audits/audit_independent_latency.py`、`docs/INDEPENDENT_LATENCY.md` |
| `independent-tiles-baseline-015aa60` | 分块并行与精简诊断前的完整 015aa60，与 independent-latency-v2 为同一提交；完整原始快照与仅覆盖共同评测脚本的运行副本分别核对 SHA | Git 标签、基线 manifest 与执行 overlay 清单，白线基线包字节不变 |
| `independent-tiles-v3` | 同一帧按块组平衡观察任务、按原序统一拟合、可选精简诊断与紧凑内部描述符；显式 auto 在单线分组、双线保留父线并行；P99/连续慢帧和实际工作量严格对照 | `white_line/block_lsd.py`、`white_line/parallel_observation.py`、`docs/TILE_GROUPS.md` |

本表路径记录对应标签当时的目录布局；当前模块、示例和测试迁移见 [CODE_LAYOUT_MIGRATION.md](CODE_LAYOUT_MIGRATION.md)，下面面向 main 的复现命令使用当前路径。

前四个标签标记最初整理时导入各阶段内容的提交，不还原不存在的逐步开发提交。`continuity-v4` 及后续提交记录独立仓库建立后的实际改动。早期历史标签保留原始代码和冻结包，不将历史代码重写到主 `white_line/` 实现中；`weak-line-v3` 标签可直接检出当时完整主实现。main 同时保存全部必要基线，做版本对比无需切换标签。包内 `__version__` 不是上述实验阶段标签。

原始附件由 `docs/provenance.json` 记录 SHA256；三个 tracker 冻结包各自包含 `SNAPSHOT.json` 和配置；calibrated_v1 包以独立 `SNAPSHOT.json` 记录七个冻结模块的原始字节 SHA256 和来源提交。weak_v3 还记录来源 Git 标签和提交。保留文件字节和换行形式，避免来源校验失效。历史版本的已知缺陷也保留，修正只进入当前实现。

## 使用冻结版本

在 main 的源码 checkout 中，按 README 创建环境并安装本地包后，可以分别导入：

```python
from white_line.baseline import BaselineDetector as OriginalDetector
from white_line.baselines.stage12.tracker import TemporalLineTracker as HardBandTracker
from white_line.baselines.soft_v2.tracker import TemporalLineTracker as SoftV2Tracker
from white_line.baselines.weak_v3.tracker import TemporalLineTracker as WeakV3Tracker
from white_line.tracker import TemporalLineTracker as CurrentTracker
from white_line.baselines.calibrated_v1.calibrated_pipeline import CalibratedWhiteLineSegmenter as CalibratedBaseline
from white_line.protection import ProtectedWhiteLineSegmenter
from white_line.baselines.protection_v1.protection import ProtectedWhiteLineSegmenter as ProtectionV1Baseline
from white_line.baselines.full_line_v1.full_line import FullLineSegmenter as FullLineV1Baseline
from white_line.full_line import FullLineSegmenter

original = OriginalDetector()  # 原始检测器的 OpenCV 形状兼容包装
hard = HardBandTracker()
soft_v2 = SoftV2Tracker()
weak_v3 = WeakV3Tracker()
current = CurrentTracker()
robust_weak = CurrentTracker(visibility_background_mode="robust_weak")
calibrated_baseline = CalibratedBaseline()
protected = ProtectedWhiteLineSegmenter()
protection_v1 = ProtectionV1Baseline()
full_line = FullLineSegmenter(match_id="your-match")  # 直播前先观察预热并 freeze_widths
full_line_v1 = FullLineV1Baseline(match_id="your-match")
refined = FullLineSegmenter(match_id="your-match", observer_mode="profile", tracking_mode="adaptive")
```

`OriginalDetector.detect()` 输出原始几何线带，不与 tracker 的 `visible_mask` 混为同一语义。冻结 tracker 可供统一评估入口导入；冻结目录中的历史 CLI 含有当时的相对目录约定，不直接运行那些 CLI。main 的 `scripts/evaluation/run_compare.py` 比较原始和修复检测器，`scripts/evaluation/run_visibility_compare.py` 同场比较 hard、soft_v2、weak_v3、默认时序修复、默认空间消融和可选弱线增强。

下面在仓库根目录执行。`python` 表示已激活的虚拟环境解释器；也可显式替换为 Windows 的 `.\.venv\Scripts\python.exe` 或 Linux/macOS 的 `.venv/bin/python`：

```text
python -m unittest discover -s tests -t . -v
python scripts/evaluation/run_compare.py --repeats 3 --warmup 1 --profile-repeats 1 --output outputs/compare_reproduced
python scripts/evaluation/run_visibility_compare.py --output outputs/visibility_reproduced --suites static synthetic derived weak --frames 40 --save-confidence-arrays
python scripts/evaluation/run_visibility_compare.py --output outputs/visibility_1080p_reproduced --suites synthetic --cases pan_zoom --frames 60 --width 1920 --height 1080 --fps 30
python scripts/evaluation/run_visibility_stress.py --output outputs/stress_reproduced --frames 60
python scripts/evaluation/run_weak_holdout.py --output outputs/weak_holdout_reproduced
```

评估输出使用新的目录；不要覆盖随仓库保留的历史证据。七张实拍 ROI 没有人工像素标注，其派生连续帧不能代替真实直播验收。合成真值、抖动指标和耗时边界见[当前改进说明](CONTINUITY_V4.md)及[v3 说明](WEAK_LINE_RECOVERY.md)。不同机器或依赖版本的时间、数值结果可能不同；`requirements-baseline.txt` 记录原测量环境，并非跨平台锁文件。

## 保留与重建的评测资料

保持输出的性能阶段保留完整源码基线 Git 标签、687 帧 CPU 同轮数字对照、七图合成差值及真实 GPU 广告接入记录。LSD/profile 各自与同一观察器的优化前版本比较；固定素材和旧全屏预投影素材属于不同工作负载。复现及限制见[实时性能说明](REALTIME_PERFORMANCE.md)。

剖面与自适应跟踪阶段保留五方法同场对照、七图与合成媒体、真实预热诊断，以及当前帧 CPU 分割到 GPU 局部 ROI 合成的直接计时。完整记录及限制见[本轮说明](REFINED_LINE.md)。新增冻结 `full_line_v1` 的原始来源文件、嵌套清单及标签均保持历史字节，默认已有业务入口不会自动切换到新观察模式。

全线固定宽度阶段新增 7 图、派生连续帧、真实片段与 1080p 合成三方对照，发布精选合成/七图媒体与数字摘要。第一轮暴露了单双边支持切换和失检回摆；修复后的正式结果与剩余限制见[全线固定宽度说明](FULL_LINE_LSD.md)。真实广播媒体仍仅存在本地缓存。

保护 alpha 阶段保留七图与合成数据的精选实际广告合成、视频、指标和审计记录；完整逐帧 NPZ 不全部发布。真实广播片段只发布统计与来源说明，其原图和派生广告媒体仍在本地缓存。详见[保护合成对照](PROTECTION_ALPHA.md)。

已标定流程的公开广播原图及派生媒体仅存于本地 ignored 缓存，仓库保留下载脚本、来源/标定 manifest、统计与合成展示。克隆后按[三 ROI 说明](CALIBRATED_ROI_PIPELINE.md)下载并回放。原七图和旧基线不变；新标签不表示原自动 tracker 被替换。

本地完整开发输出为数 GB。仓库只纳入精选历史与当前评测资料，包括文档和 HTML 报告需要的关联文件、图像/回放、最终汇总报告及测试日志；当前文件数、总大小和逐文件 SHA256 以 [repository_artifacts.json](repository_artifacts.json) 为准。原始七图、压缩包、源码、配置和必要历史基线完整保留。

未展示的派生逐帧图像、置信度数组和部分中间试验缓存没有全部纳入 Git。一些 JSON 中记录的逐帧或缓存路径仍指向当时完整运行的产物；这些字段保留原记录，不能据此假定克隆后每个缓存文件均存在。需要完整逐帧证据时，用上述命令在新目录重建。HTML 报告应在克隆后本地打开；GitHub 文件页本身不执行 HTML。

最初的仓库导入不修改算法；v4 开始记录导入后的实际改进及新评估，不将历史输出包装成新的验证结果。源码和对应结果的限制以各阶段文档为准。

## 持续集成

`.github/workflows/tests.yml` 在 Windows、Python 3.12 环境验证纯 Python/缺失可选原生内核的回退，在 Linux 构建并要求原生证据及 alpha 内核加载后运行测试。它检查源码契约、冻结文件哈希和现有回归用例，不运行大型评估、不上传媒体、不发布软件，也不验证真实直播性能。
