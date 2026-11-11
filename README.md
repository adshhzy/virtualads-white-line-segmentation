# White Line Segmentation

virtualAds 内独立的足球白直线检测/分割优化子项目，来自[原始讨论](https://chatgpt.com/c/6adb4360-3e00-83ec-8c27-b344f1ff12b8)。业务入口接收完整图像与逐帧标定，仅保护中圈内中线、左右禁区弧下直线三个固定子段。新入口预热冻结场次线宽，沿整条物理父线分块观察并修正位置，再输出广告保留原视频所需的 `protection_alpha`；原 `visible_mask` 与上一版保护入口继续保留。原始附件、自动单目标 tracker 与历史基线完整保留。

## 接回原系统

外部已经提供白线投影端点和像素线宽时，使用 `process_projected()`。完整输入/返回合同、多线程同步调用、有序与独立模式切换、ROI `protection_alpha` 到原 GPU renderer 的接法，见[外部投影接入文档](docs/PROJECTED_ENDPOINTS_INTEGRATION.md)。可直接运行[完整示例](examples/projected_endpoints_demo.py)，并查看[此前的 1080p 接入合同演示](outputs/projected_endpoints_integration_release/python/index.html)。

交给 coding agent 融合时，先让它阅读根目录的 [AGENT.md](AGENT.md)；[AGENTS.md](AGENTS.md) 提供自动发现入口。两份说明明确原系统与子模块的职责、同步接口、帧身份、坐标/线宽和合成语义。当前默认保护策略见下文；冻结历史基线保持原字节。

## 代码与工具目录

运行代码、实验实现、业务示例和开发脚本分别放在 `white_line/`、`experiments/`、`examples/` 和 `scripts/`。核心导入仍使用 `white_line.full_line`、`white_line.synchronous_ordering` 等原路径；部署 wheel 只安装 `white_line` 包。测试按功能分为六组。目录职责见[代码库结构](docs/REPOSITORY_STRUCTURE.md)，本次文件与模块迁移见[清理与迁移说明](docs/CODE_LAYOUT_MIGRATION.md)。历史基线和已发布结果保留原始字节。

| 目录 | 用途 |
|---|---|
| `white_line/` | 运行包：算法、同步接口、投影、跟踪、兼容路径与广告保护；`baselines/` 和 `legacy/` 保留原字节 |
| `experiments/` | 评测实现、公开数据适配与合成场景，仅从源码 checkout 使用 |
| `examples/` | 完整业务接入示例，可独立阅读和运行 |
| `scripts/evaluation/`、`scripts/benchmarks/` | 效果回放、版本对照与耗时评测 |
| `scripts/data/`、`scripts/visualization/` | 公开数据准备、截图拼图与局部展示 |
| `scripts/audits/`、`scripts/integration/` | 结果审计、实际渲染和端到端接入检查 |
| `scripts/diagnostics/`、`scripts/development/`、`scripts/release/` | 问题诊断、原生构建与测试、报告发布工具 |
| `tests/`、`configs/`、`data/`、`docs/`、`outputs/` | 回归测试、参数、输入资料、文档与评测结果 |

## 独立仓库快速开始

白线核心与参考合成不需要父项目 `virtualAds` 或 GPU；真实 GPU 广告接入需要现有 `virtualads.ImageRenderer`。使用 Python 3.10+；本次验证环境和 CI 使用 Python 3.12。在已认证 GitHub 账号的 PowerShell 中执行：

```powershell
git clone https://github.com/adshhzy/virtualads-white-line-segmentation.git white_line_segmentation
cd white_line_segmentation
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[visual-report]"
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
.\.venv\Scripts\python.exe scripts/evaluation/run_compare.py --repeats 3 --warmup 1 --profile-repeats 1 --output outputs/compare_fresh
```

Linux/macOS 可用 `python3 -m venv .venv` 创建环境，并将上述 Python 路径换成 `.venv/bin/python`。`scripts/evaluation/run_compare.py` 对比原始 ADV、修复 ADV 和修复 STD；当前可见像素与三份冻结 tracker 的对比用 `scripts/evaluation/run_visibility_compare.py`，详见[版本和复现说明](docs/REPOSITORY_HISTORY.md)。每次评估应指定新的输出目录。

默认样本、配置和测试数据来自本仓库；评测应在源码 checkout 中使用 editable 安装。单独安装 wheel 不包含 `experiments/`、`examples/`、`scripts/`、测试、样本和文档。中文展示脚本需要可用的中文字体；Windows 默认使用微软雅黑，其他系统请通过 `--font` 指定本机字体文件。GitHub 上的 HTML 文件是报告源码，克隆后用浏览器打开本地文件查看。

仓库保留原始附件、三份 tracker 冻结源码、标定入口冻结源码及精选历史/当前报告；大体积派生帧和置信度缓存不全部纳入 Git。历史版本的导入方式、标签含义和产物边界见[仓库历史](docs/REPOSITORY_HISTORY.md)。

## 当前实现

**当前默认采用严格几何保护，并限制独立逐帧的位置修正。** `FullLineSegmenter` 默认 `protection_policy="strict"`，外边距、外羽化和端点延长均为零，几何范围内完整保留当前原视频；独立修正连续加权并限制为相对本帧投影不超过 4px 且不超过可见子段宽度的两倍；小于实际上限 75% 的高置信修正保留原幅，仅在上限附近平滑饱和。旧版完整保留为 `protection-band-baseline-d39e108`（`d39e108`），旧 `ProtectedWhiteLineSegmenter` 和独立 `protection_alpha()` 的 expanded 默认仍兼容保留。严格范围不等于真实白漆真值，也不能消除上游投影抖动；窄条带可能漏漆、缺漆处仍保留草地。配置、边界、兼容参数和同输入复现见[严格保护说明](docs/STRICT_PROTECTION_BAND.md)。

v2 同输入质量复验已完成：strict 满足自身几何外 alpha 为零，并显著减少额外几何保护；但 180 帧合成的加权白漆侵入从 0.1100% 增至 8.8224%，420 帧照片派生序列的相对 mask 变化也增大，不能称为整体准确率或视觉稳定性全面提高。完整数值和代价见[严格保护质量复验](docs/STRICT_PROTECTION_BAND.md)，视觉与全部证据见[本轮统一入口](outputs/strict_band_release/index.html)。当前单线四调用主测平均/P95 为 7.553/9.803ms，双线为 10.205/12.562ms，双线未达到 <10ms；反向复验方向翻转，不能宣称持续加速。下面的性能数字属于各自记录的历史源码和默认策略。

**此前独立模式同输入对照支持显式使用 3 个观察进程。** 同输入单/双线各 600 帧主测及反向顺序各 240 帧复验后，三进程单线并发均值两轮均改善约 2.4–2.5%，P95 分别由 8.053/7.811 ms 降至 7.500/7.461 ms；双线并发均值和 P95 的变化在约 1% 内且方向翻转，但两轮 ≥10 ms 帧数及最长慢帧串均略增，独占均值也增加约 0.01–0.06 ms。结合此前三线收益，推荐 `independent_workers=4, observer_workers=3, observer_execution="process", observer_granularity="auto", tile_group_size=2, diagnostics_level="minimal"` 及原生后端。两轮共 1200+480 个配对输入、6720 次调用的完整输出和实测工作量一致；该轮没有改变当时的构造默认值及算法，也不保证每帧低于 10 ms。数据、资源成本和推荐边界见[观察进程数量对照](docs/OBSERVER_WORKER_COMPARISON.md)。

此前版本三线同现配置的实测见[三线长度与耗时](docs/THREE_LINE_PERFORMANCE.md)：1080p 同一组 600 帧中，每帧两观察进程的四线程同步调用平均 / P95 为 **10.517 / 11.500 ms**；显式改为三观察进程后为 **8.232 / 9.664 ms**，仍有 10/600 次调用达到或超过 10 ms。两种配置完整输出及检测工作量一致，未改变算法或默认配置；这是已知标定合成全景的独立模式测量。

**新增块组并行、精简诊断与按视野路由。** 保留 `independent-latency-v2`（`015aa60`）完整基线，显式选择 `observer_granularity="auto", tile_group_size=2, diagnostics_level="minimal"` 后，单线使用块组并行，多线沿用父线并行，默认仍为 `parent/full`。该版源码每视野 600 帧 primary 四调用突发均值为 **6.906 / 9.022 ms**，P95 为 **8.316 / 9.894 ms**，P99 为 **11.431 / 11.391 ms**；单线 20/600、双线 24/600 帧达到或超过 10 ms。单线有一段 20 帧连续慢帧，worker 多阶段 elapsed 增加的原因仍未知；唯一一次同源码、同输入的单线 600 帧重复未复现此异常（P95 **7.830 ms**、P99 **8.637 ms**、最大 **9.408 ms**、零慢帧），两组都保留，重复不替换 primary。三种候选各自对照相同 1423 个正式输入，另有 600 帧重复，完整输出、实测块数/采样/LSD 与其他工作量计数均一致，606 项原生预加载测试通过。该版数据、强制分组 full/minimal 的收益与退化、独立源码重建证据和完整预览见[分块并行与诊断说明](docs/TILE_GROUPS.md)。下段为上一独立并发版本的历史测量。

**新增独立模式并发加速与完整耗时分解。** 保留 `independent-frames-v1`（`bffc10c`）为基线，通过四个常驻帧进程隔离并发执行，借用同一共享输入、使用原生 alpha，并省去重复几何计算和未使用候选对象。该版源码重验的 1080p 单/双线各 180 帧中，四调用突发 P95 由 **23.10 / 31.87 ms** 降至 **9.29 / 9.82 ms**；独占 P95 为 **8.07 / 8.85 ms**。两种视野并发均有 7/180 帧超过 10 ms；该版 24 帧短测的双线 P95 为 **10.104 ms**（21/24 帧 <10 ms），均原样保留。583 个输入的优化前后、独占/并发完整输出均逐字节一致，579 项原生预加载回归通过。新配置须显式启用，API 保持同步，有序版本继续保留；配置、详细分项、内存/启动成本、当时重验证据及此前临界测量见[独立模式耗时说明](docs/INDEPENDENT_LATENCY.md)。标签为 `independent-latency-v2`，完整基线另标记为 `independent-10ms-baseline-bffc10c`。下面数字均为各历史阶段的独立测量。

**支持有序平滑和独立逐帧两种模式。** 通过 `processing_mode="ordered"` / `"independent"` 选择，默认保持有序平滑。两条路径共享投影、分块 LSD、鲁棒 SVD、门控和 alpha 生成。独立模式不读取或提交历史，支持多个线程同步乱序调用；空闲时可用 `set_processing_mode()` 切换，恢复有序模式时显式指定下一序号并清除旧位姿历史。原有序版保留为 `synchronous-ordering-v1`，双模式初版标签为 `independent-frames-v1`。接入、生命周期、资源等待及验证见[双模式说明](docs/PROCESSING_MODES.md)。下段数字为上一有序接入版本的历史测量。

**新增多线程同步乱序入口。** `SynchronousOrderedSegmenter` 接收多个前置线程的同步调用，按预先分配的连续 `input_seq` 恢复三帧内的到达乱序，每个线程仅执行并返回自己的帧。全部帧保留，时序核心仍逐帧串行；切镜在源顺序轮到时才重置，错误的运动参考会在核心调用前拒绝。223 帧七图及单/双线 1080p 对照全部逐字节一致、零丢帧，469 项回归测试通过。排序等待单独计时，本轮单/双线核心 P95 为 7.93 / 9.54 ms，含等待的同步调用 P95 为 31.36 / 37.71 ms。接口、序号、容量和前置线程要求见[同步接入说明](docs/SYNCHRONOUS_ORDERING.md)。新标签为 `synchronous-ordering-v1`，之前的 `module-10ms-v1` 完整保留。

**历史 10ms 配置验收只看白线模块。** 新增显式实时配置：外部运动参数、局部预处理、原生 C 证据计算及三个常驻 CPU 观察进程，使用独立管道和共享输入。三个 1080p 三目标场景、180 帧同轮平均 **19.80 → 8.33 ms**，P95 **20.99 → 9.34 ms**；进程预启动单独记录，逐帧耗时包含输入复制和 IPC。180 帧中 4 帧达到或超过 10 ms，最慢 15.13 ms，因此本轮达到 P95 目标。七图及连续帧共 873 次输出比较全部逐字节一致，452 项测试通过。详见[10 ms 配置、构建与实测](docs/TEN_MS_MODULE.md)、[七图合成对照](outputs/ten_ms_final/seven_static/index.html)。

默认仍为单工作线程；要使用上述实时配置，需构建可选原生内核并显式选择 `observer_workers=3, observer_execution="process", observer_options={"backend": "native"}`，在比赛预热阶段调用 `start_observers()`。该核心性能版本标记为 `module-10ms-v1`，优化前完整版本保留为 `module-10ms-baseline-f4a0dec`（亦为 `block-lsd-v2`）。此前分块优化及独立模块测量保留在[分块 LSD 提速说明](docs/BLOCK_LSD_PERFORMANCE.md)和[单模块耗时](docs/SEGMENTATION_MODULE_BENCHMARK.md)。相机估计、广告合成和 GPU 不计入这些模块指标。

**新增保持输出的性能优化和有界 CPU/GPU 流水线。** 默认 LSD/EMA 的 1080p 三目标 CPU 核心由同轮平均 26.79 ms 降至 22.58 ms；687 帧同输入对照中，两种观察器各 573 次输出比较均逐字节相同。加入实际运动估计和固定源素材 GPU 合成后，本机 RTX 4090 短序列的流水线持续吞吐为 36.98–37.78 fps；30 fps 节拍回放无丢帧、无持续输入积压，720 份完整输出与对应串行结果一致。此为有限回放，单帧延迟/输出间隔仍有波动，不含采集编解码和完整生产回调。完整源码基线保留为 `realtime-baseline-b509909`；改动、接入与全部边界见[实时性能说明](docs/REALTIME_PERFORMANCE.md)，[七图新旧对照](outputs/realtime_release/seven_static/index.html)。

**本轮新增剖面定位与观测不确定性跟踪。** `FullLineSegmenter` 可显式选择 `observer_mode="profile", tracking_mode="adaptive"`，沿父线的局部亮度剖面提供位置证据，运动对齐后的几何与协方差共同控制更新幅度；物理宽度仍只在预热学习，直播严格使用相机投影。另保留 LSD 与 LSD 后剖面精修两条路径。默认 `lsd/ema` 保持兼容，原可见 mask 接口不变。

修改前的 `full-line-lsd-v1.1` 已按原始字节冻结在 `white_line/baselines/full_line_v1/`。本轮还修复了预热宽度被少量范围内样本误导的问题，加入共享预处理、五方法消融和逐帧 CPU 到真实 GPU 局部 ROI 合成测量。接口、实测收益和未通过的条件见[本轮说明](docs/REFINED_LINE.md)。

补充的[公开留出验证](docs/PUBLIC_HOLDOUT_V1.md)保持算法冻结，另测 4 个此前未使用的 TS 片段、120 帧。三个片段可冻结模板坐标宽度，但缺少独立实测漆宽；自适应跟踪在两段改善、两段退化，尚不支持替换默认。新清单、复现下载器及全部数字证据已保留，广播媒体仅作本地缓存。

```text
python scripts/evaluation/run_refined_compare.py --output outputs/refined_trial
```

**新增 `FullLineSegmenter`：固定物理线宽 + 全线分块 LSD + 运动补偿跟踪。** 预热按帧汇总可靠双边测宽并显式冻结，直播将采样点统一到全图做稳健加权 SVD；两端宽度严格取当前相机投影，仅规定子段输出 alpha。短时缺观测保持运动预测位置，超时再回退。新入口不计算可见像素 mask，旧接口原样保留。

修改前的 `protection-alpha-v1`（143c515）按原字节冻结在 `white_line/baselines/protection_v1/`。对照包含旧版、全线新版和共用冻结宽度的仅子段消融；七图只有裁剪上下文，不能用于证明全线预热测宽。实测收益、退化、接口与复现见[全线固定宽度说明](docs/FULL_LINE_LSD.md)及[最终精选报告](outputs/full_line_hold_release/published/index.html)。

```text
python scripts/evaluation/run_full_line_compare.py --output outputs/full_line_trial
```

**上一版广告保护入口 `ProtectedWhiteLineSegmenter` 继续保留。** 从已知标定或投影端点生成有限条带，用运动对齐与独立的位置/宽度更新稳定 `protection_alpha`，接入实际 `ImageRenderer` 的原视频保护权重；`visible_mask` 继续作为可见像素输出。修改前的标定版本按原字节冻结，`weak-line-v3` 标签保持不变。

已完成 7 张困难原图、168 帧照片派生运动、80 帧真实片段和 96 帧原生 1080p 三区域合成对照，共 351 帧；240 项单元测试通过。照片派生序列的新 alpha 对齐变化比可见基线低约 65%，但缺漆处会保留草地槽，准确投影上的额外修正也可能增加保护面积。这里没有把连续条带当成白漆分割真值，亦未宣称已达到完整直播端到端预算。

查看[接入、正式指标与限制](docs/PROTECTION_ALPHA.md)、[七图实际合成](outputs/protection_release/seven_static/review/index.html)、[破损/模糊局部](outputs/protection_release/seven_static/focus/index.html)和[派生连续帧](outputs/protection_release/seven_derived/review/index.html)。

```text
python scripts/evaluation/run_protection_compare.py --suites seven derived synthetic --frames 24 --output outputs/protection_trial
```

**原 `CalibratedWhiteLineSegmenter` 可见像素接口继续保留。** 临时前置系统读取 WorldCup2014 / TS-WorldCup 的公开标定，已跑通 12 张静态全图、两个各 40 帧的真实连续片段，以及三目标同时入画的 1080p 合成序列。每帧保留目标身份和有限线段端点，以局部像素证据生成 `visible_mask`；原 `integration` 的几何条带接口不变。

```text
python scripts/data/prepare_calibrated_samples.py
python scripts/evaluation/run_calibrated_demo.py --manifest data/calibrated_demo/ts_worldcup.json --output outputs/calibrated_trial
```

接入 API、模板坐标、复现命令、耗时及失败样例说明见[已标定三 ROI 流程](docs/CALIBRATED_ROI_PIPELINE.md)。该阶段 198 项测试通过。公开源图原生为 720p，TS 的 25 fps 是回放假设；真实视频仍有白衣球员误分和端点附近圆弧吸附。公开源图留在本地缓存，仓库保留可复现 manifest、统计及[合成展示](outputs/calibrated_roi_isolated/synthetic/index.html)。

以下描述继续保留的自动单目标 tracker 路线，与上述逐帧标定入口区分：

**当前默认 tracker 保留 weak-line-v3 的空间判定，改进运动对齐后的时序支持。** 默认背景模式为 `visibility_background_mode="v3"`，仍使用扩展搜索区和几何软约束。时序修复补偿半像素采样缺口、归一化有效历史年龄，并为成熟弱证据提供有时限的迟滞；当前暗处、未知背景、无测量和显式遮挡仍清除输出。评分不是语义概率或合成 alpha。

可选的 `visibility_background_mode="robust_weak"` 使用稳健密集侧背景、强弱上下文的连续混合和弱门槛后的几何软约束，面向弱线恢复。它在部分场景会增加抖动，因此没有设为默认。两种模式的实现、收益和回退见 [v4 对照说明](docs/CONTINUITY_V4.md)、[七图与局部对照](outputs/continuity_v4/main/review/index.html) 和 [连续帧报告](outputs/continuity_v4/main/index.html)。原始代码、stage12、soft_v2 和 weak_v3 都独立保留；`weak-line-v3` 标签不变，冻结源码位于 `white_line/baselines/weak_v3/`，附 SHA256 和来源提交。

`visible_mask` 可以超出窄 `geometry_band`；后者仅供几何诊断，调用方不应再用它裁剪输出。`visibility_mode="soft_spatial"` 可关闭像素时序，`visibility_mode="legacy"` 是历史硬条带路径，与新背景参数 `"v3"` 不同。默认配置为 `configs/visibility_soft.json`，可选弱线增强配置为 `configs/visibility_robust_weak.json`。历史 v3 实现和原始结果保留在 [WEAK_LINE_RECOVERY.md](docs/WEAK_LINE_RECOVERY.md)，更早的软约束实现在 [VISIBILITY_SOFT_TEMPORAL.md](docs/VISIBILITY_SOFT_TEMPORAL.md)。

此前两个阶段的实现与实测结果见 [docs/IMPLEMENTATION_STAGE12.md](docs/IMPLEMENTATION_STAGE12.md)。白线核心使用 CPU OpenCV；未加入学习模型或语义遮挡网络。本轮新增的保护 alpha 与真实 GPU 合成接入见上文；合成序列验证不等于真实直播验收。

前两阶段历史产物：[原图三版本对比](outputs/comparison/contact_sheet.jpg)、[时序合成对比](outputs/stage12_final/comparison.mp4)、[1080p 结果](outputs/stage12_1080p_final/report.json)、[ROI 视频回放](outputs/video_1080p_roi/comparison.mp4)。当时 66 项测试通过；1080p 单目标受控测试自动 tracker P95 为 27.26 ms，此数据不代表当前版本，真实比赛与多目标预算尚待验证。

7 张原图的历史 hard-band 几何/可见 mask 展示见 [逐图浏览报告](outputs/seven_sample_masks/index.html)、[二值对照 1](outputs/seven_sample_masks/raw_page1.png)、[二值对照 2](outputs/seven_sample_masks/raw_page2.png) 和 [草地/模糊局部](outputs/seven_sample_masks/focus_damage_blur.png)。每图独立冷启动，无人工线或遮挡输入；6 张建立目标，模糊图 `2222222` 为 SEARCH/unknown，正式输出均为空。其候选剖面质量约 0.263，低于 0.35 接纳门限。其余图 visible 保留 geometry 像素约 78%–95%，并不代表对应准确率。球员附近局部未见实际覆盖目标线，不能代替遮挡验证。

该展示可通过 `scripts/visualization/run_sample_panels.py --output <新目录>` 重建，需要 Pillow 和中文字体（本机已具备；可用 `--font` 指定）。`geometry_band/`、`visible_mask/` 保存原尺寸 0/255 PNG；`panels/` 保存原尺寸三列对照，`focus/` 为同坐标局部的 3× 最近邻放大，`report.json` 记录配置、状态、裁剪框及来源哈希。算法与阈值不因绘图而改变。

## 已有 virtualAds 环境运行方式

以下保留原开发环境的调用方式。独立克隆请使用上面的快速开始；已有 `E:\dev\virtualAds` 和 `env\court_detector` 环境时，在父目录 PowerShell 中执行：

```powershell
.\white_line_segmentation\scripts\benchmarks\run_benchmark.ps1
```

默认复用 `env\court_detector\Scripts\python.exe`，无需下载模型、安装新依赖或配置 GPU。也可直接运行：

```powershell
.\env\court_detector\Scripts\python.exe .\white_line_segmentation\scripts\benchmarks\run_benchmark.py
```

验证原始附件哈希、兼容层行为、7 张样例输出契约和 profiling 一致性：

```powershell
Push-Location .\white_line_segmentation
..\env\court_detector\Scripts\python.exe -m unittest discover -s tests -t . -v
Pop-Location
```

独立环境使用 Python 3.10+，安装 `requirements.txt` 或 `pip install -e .`。`requirements-baseline.txt` 记录本次已有环境的精确包版本，不代表跨平台锁文件。`segment_utils.py` 保留供后续整帧集成参考，若直接导入它，还需 `pip install -e ".[legacy-integration]"` 安装 loguru；ROI 基线无需此依赖。

## 输出和参数

默认输出到项目内 `outputs/baseline/`：

- `report.json`：运行环境、配置、逐图测量、阶段计时及文件来源。
- `metrics.csv`：逐图耗时和 mask 统计。
- `masks/`、`overlays/`：0/255 mask 与红色半透明叠加图。
- `contact_sheet.jpg`：全部样例的原图/叠加对照。

本机首次验证的测量与观察见 [docs/BASELINE_REPORT.md](docs/BASELINE_REPORT.md)，优化顺序见 [docs/OPTIMIZATION_PLAN.md](docs/OPTIMIZATION_PLAN.md)。

针对 NVIDIA GPU、1080p 25/30 fps 的整体方案见 [docs/REALTIME_DESIGN.md](docs/REALTIME_DESIGN.md)；其中前两阶段现已实现，后续学习模型和直播集成仍是计划。

默认每图预热 3 次、测量 30 次，复用检测器，OpenCV 单线程；读图、写图和额外 5 次阶段分析不计入正式总耗时。每次运行会更新指定输出目录，保留对比实验时请使用不同 `--output`。

```powershell
.\env\court_detector\Scripts\python.exe .\white_line_segmentation\scripts\benchmarks\run_benchmark.py --help
.\env\court_detector\Scripts\python.exe .\white_line_segmentation\scripts\benchmarks\run_benchmark.py --input .\white_line_segmentation\data\samples\jpeg --output .\white_line_segmentation\outputs\trial01 --repeats 100
```

默认配置和样本路径相对子项目目录；显式指定的相对路径按当前工作目录解析。输出目录不能等于或包含输入目录，计划输出也不能覆盖原图或配置文件。`configs/baseline.json` 中 `detector: {}` 使用附件原始默认参数，后续实验可以填入构造参数；不要把原代码中暂时无效的 `use_upscale` 当作已修复开关。

## 接口与目录

```python
from white_line.baseline import BaselineDetector

detector = BaselineDetector()  # 每个处理实例复用
mask = detector.detect(image_bgr)  # uint8 BGR (H,W,3) -> uint8 (H,W), 0/255
```

**上述原始基线接口的 mask 是几何线带，遮挡可见性未知。** 不等同于当前 tracker 的可见白线像素分割，也不是合成 alpha。现有 7 张图没有人工标签，因此不提供准确率、IoU 或 Dice。

| 路径 | 用途 |
|---|---|
| `white_line/legacy/` | 原始附件，字节不变 |
| `white_line/baseline.py` | OpenCV 4/5 线段形状适配、输入契约、独立 profiling |
| `experiments/benchmarks/benchmark.py` | 可复用评测实现；CLI 在 `scripts/benchmarks/` |
| `configs/baseline.json` | 检测参数和基准设置 |
| `data/source/`、`data/samples/` | 原始压缩包及 ROI |
| `data/manifest.json` | 样本哈希、尺寸及待补标注字段 |
| `docs/provenance.json`、`docs/REFERENCE.md` | 来源校验与对话摘要 |
| `docs/OPTIMIZATION_PLAN.md` | 已确认缺陷、迭代路线和验收标准 |
| `tests/` | 基线兼容性和来源校验 |

基线始终保留原行为，包括其缺陷。下方是原有修复与自动跟踪入口；逐帧标定的三 ROI 入口见上文。公开 H 数据已完成集成验证，用户生产 K/w2c 仍待实机联调。

## 修复版和连续帧对比

以下示例沿用已有 `E:\dev\virtualAds` 开发环境路径；独立克隆时，在仓库根目录使用 `.\.venv\Scripts\python.exe`，并去掉脚本和参数路径中的 `white_line_segmentation\` 前缀：

```powershell
# 同一批原图：原始 ADV、修复 ADV、修复 STD，检测耗时与 profiling 分开运行
.\env\court_detector\Scripts\python.exe .\white_line_segmentation\scripts\evaluation\run_compare.py --repeats 10 --warmup 1 --profile-repeats 1

# 合成运动、破损/遮挡、消失/切镜序列；输出必须是新目录或空目录
.\env\court_detector\Scripts\python.exe .\white_line_segmentation\scripts\evaluation\run_synthetic.py --include-legacy --output .\white_line_segmentation\outputs\synthetic_trial

# 真实视频：ROI 使用 X Y W H；省略 ROI 则处理整帧中的单条候选线
.\env\court_detector\Scripts\python.exe .\white_line_segmentation\scripts\evaluation\run_video.py --input 'D:\clips\football.mp4' --roi 800 100 240 800 --max-frames 300 --config .\white_line_segmentation\configs\stage12.json --output .\white_line_segmentation\outputs\football_trial
```

`scripts/evaluation/run_compare.py` 输出三版本掩码、叠加图、接触表、JSON/CSV；原图没有人工标签，报告中的 agreement 是预测之间的变化，不是准确率。`fixed_std` 显式采用 STD，算法与原始 ADV 存在差别，仍保留 `fixed_adv` 消融对照。

`scripts/evaluation/run_synthetic.py` 比较逐帧 Fixed、简单几何 EMA、自动运动跟踪、已知运动诊断和可选原始基线。两跟踪器仅首帧收到生成器几何先验；自动运动版本不接收后续真值运动或切镜。默认没有真值遮挡输入。`sequence.npz` 保存被测的精确像素，MP4 仅供有损回放。

`scripts/evaluation/run_video.py` 逐帧处理，不跳帧；支持 `--initial-line X0 Y0 X1 Y1 --initial-width 6` 指定首帧整帧坐标先验，支持 `--include-legacy` 加原始对照。输出 `comparison.mp4`、逐帧 JSON/CSV 与汇总。文件回放按源 FPS 构造时间戳，适用于恒帧率输入；真实流接入应直接传入采集时间戳。所有耗时排除解码、编码、可视化和文件 I/O，不能当作端到端直播时延。

## 跟踪接口

在子项目目录运行，或安装本地包后导入：

```python
from white_line.fixed import FixedDetector
from white_line.tracker import TemporalLineTracker

tracker = TemporalLineTracker(detector=FixedDetector(lsd_refine="STD"))
for frame_id, timestamp_ms, frame_bgr in stream:
    result = tracker.process(
        frame_bgr, frame_id=frame_id, timestamp_ms=timestamp_ms,
        roi_bbox=(800, 100, 1040, 900),  # 整帧 xyxy，右下端不包含
        # motion_h=H_previous_to_current,  # 可选：可靠的前帧到当前帧 3x3 投影
        # motion_mask=valid_background,    # 可选：非零为可用于背景运动的像素
        # occlusion_mask=foreground,       # 可选：同帧、非零为遮挡像素
        # force_cut=shot_changed,
    )
    band = result.geometry_band
    visible = result.visible_mask
```

每个流/目标复用一个 tracker，按时间顺序调用，禁止并发调用同一实例。`frame_id` 和毫秒时间戳必须严格递增；正常视频帧差、超过 250 ms 的间断、画面尺寸变化、切镜均有明确处理。ROI 可移动，几何始终保存于整帧坐标。默认背景运动是 LK + RANSAC 相似变换，不能代替大视角变化所需的可靠相机单应矩阵。多个目标宜共享外部运动估计，不能把三个独立 tracker 的成本当成一次。

`TRACKING` 表示当前观测支持，`DEGRADED` 表示可靠运动下短时预测（默认最多距上次有效观测 160 ms），`LOST/SEARCH` 不输出有效线带。短期搜索记忆仅用于重新寻找当前观测，不能生成几何输出。`visible_mask` 只在本帧可靠局部观测成立时生成，并排除传入的遮挡；否则全零且 `visibility_status="unknown"`，不能解释成已证明没有白漆。它仍是启发式，不保证辨别白衣、浅色泥土和真实白漆。不要把它或 `confidence` 直接当作 alpha。

自动切镜判断是启发式，接入端已知切镜时应传 `force_cut=True`。搜索记忆过期后的自动重捕是重新初始化；没有稳定场线 ID/投影约束时，不保证长期遮挡后仍是原来那条场线。

原有实现：`fixed.py` / `profiling.py` / `integration.py`、`observations.py` / `local_evidence.py`、`motion.py` / `tracker.py`。三 ROI 可见像素运行流程由 `white_line/projected_regions.py` / `white_line/calibrated_pipeline.py` 提供；公开数据适配已归入 `experiments/data/calibrated_data.py`，评测 CLI 为 `scripts/evaluation/run_calibrated_demo.py`。新增 `protection.py` / `protection_compositing.py` 与 `scripts/evaluation/run_protection_compare.py` 在保留该输出的同时生成稳定广告保护并完成对照合成。

版本标签、原始附件、冻结基线和精选评测资料的关系见[仓库历史与复现](docs/REPOSITORY_HISTORY.md)。
