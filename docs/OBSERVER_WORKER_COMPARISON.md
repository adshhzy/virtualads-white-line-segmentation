# 单线、双线场景的观察进程数量对照

本轮在直播常见的单线、双线视野，以完全相同的输入比较每帧 2 个与 3 个观察进程。600 帧/视野主测与预先声明的 240 帧/视野反向顺序复验均完成并通过严格审计。在本机及本轮独立模式配置下，推荐显式使用 `observer_workers=3`；双线独占有小幅延迟代价，并发长尾仍有混合变化，不保证每帧低于 10 ms。复用现有 benchmark 和分割核心，只切换观察进程数量，不调整检测块、采样、阈值、拟合、保护范围或构造器兼容默认值。

## 评测设置与计时边界

本轮于 2026-11-02 在 i9-14900KF、Windows、Python 3.12.14、NumPy 2.5.2、OpenCV 5.0.0 上测量，使用 1920×1080 的已知标定合成输入，场景为 `zoom_cut_occlusion`，主测单线、双线各 600 帧，合成时间戳为 30 fps，随机种子为 20261030。单线只覆盖中线，双线只覆盖中线加右侧禁区前沿，不代表所有左右组合和实际镜头构图。它包含缩放、切镜和遮挡，但不是真实连续直播录像。输入标定由生成器提供，不实时估计相机参数或图像运动。

测量顺序在取得三进程结果前已写入[预定方案](../outputs/observer_workers_common/PLAN.md)：主测先运行 2 观察进程的单线、双线，再运行 3 观察进程的双线、单线；并固定补做了唯一一次 240 帧/视野的反向顺序复验，先 3 进程单线、双线，后 2 进程双线、单线。两批各自配对核对输入，全部保留，不根据测量结果追加到满意为止。240 帧版本覆盖完整归一化缩放/切镜/遮挡轨迹，因此与 600 帧主测不是逐帧相同输入；两批时间不混池，复验不替代主测。

两组共同配置为：

| 配置 | 本轮设置 |
|---|---|
| 处理模式 | `independent`，无排序等待、无帧间历史融合 |
| 常驻完整帧进程 | `independent_workers=4` |
| 观察执行方式 | `observer_execution="process"` |
| 观察调度 | `observer_granularity="auto"` |
| 块组大小上限 | `tile_group_size=2`，不改变 LSD 块长和重叠量 |
| 诊断 | `diagnostics_level="minimal"` |
| 证据与 alpha | 原生后端；`compute_uncertainty=False` |
| 线宽准备 | 18 帧显式预热后冻结 |
| 输入缓冲 | `--prepare-inputs`，按形状和遮挡 dtype 提前准备 |
| 唯一比较的配置 | 每帧 `observer_workers=2` 或 `3` |

主测逐帧记录确认：单线 600 帧全部为 `tile_group`，双线 600 帧全部为 `parent`，独占和并发一致。单线的 8 个块由两个进程分为 `4+4`，三个进程分为 `4+2+2`；参与观察的进程由 2 增至 3，但最忙进程仍有 4 块。双线为 `center_midline→worker 0`、`right_penalty_front→worker 1`，两种配置都只用两个进程处理父线，第三个进程已启动但该帧没有观察任务。中线为 8 块，右线随投影范围为 5 或 6 块。

两组并未减少检测或采样，单线、双线每帧分别观察 1、2 条父线，返回 1、2 个有效目标子段 alpha。不能把创建的进程总数当成每帧实际参与检测的进程数量，也不能只看输出图像相近来代替工作量核对。

每个数据集以四帧为一批：每批先将四帧依次作独占同步调用，再让四个业务线程同时同步调用同一批输入。不是先跑完整个 600 帧独占序列，再跑完整个并发序列。主测两种调用方式各有 600 次本帧计算；两种观察配置合计核对 1200 个源输入、4800 次同步 API 调用。反向复验另有 480 个源输入、1920 次 API 调用，各自按同一四帧批次规则执行。30 fps 表示视频时间戳，四线程突发不是 30 fps 节拍回放。

完整同步调用从业务线程进入接口到拿到自己的结果，包含槽位及锁等待、输入复制、请求发送、跨进程往返、worker 计算和结果数组复制。保留首帧、切镜帧和全部慢帧，不跳过输入。输入生成、解码、18 帧线宽预热、显式进程启动及缓冲准备、广告合成、评分和写盘在调用计时外；准备和启动记录单独保留。

调用端的 worker 往返已经包含 worker 核心及内部观察 IPC；worker 阶段、父线任务和块组任务是嵌套明细，不能再次相加。elapsed 减去显式等待也不等于纯 CPU 时间。

## 同输入效果与工作量核验

主测以 2 观察进程作为对照侧、3 观察进程作为候选侧；反向复验实际审计顺序相反，baseline 为 3 进程、optimized 为 2 进程。审计页中的“基线/优化”是通用工具标签，不表示哪一组更快，也不代表另一个算法版本。下面表格始终按实际进程数量标注，文字变化均明确以 3 相对 2 计算。

| 验收项 | 主测核验结果 |
|---|---|
| 两组执行源起止一致、相同 benchmark 与生成器 | 212 个源文件一致 |
| 相同原生源码、构建记录和本机二进制 | 全部一致 |
| 单/双线各 600 帧完整输入身份及 SHA 一致 | 1200 帧一致 |
| 每帧实测父线数及 auto 路由符合视野 | 单线 1 条、tile_group；双线 2 条、parent；所有帧一致 |
| 几何、状态、bbox、两张 alpha 的 shape/dtype/SHA 一致 | 两组及独占/并发四路全部一致 |
| 四路实际块数、采样、LSD 等计数一致 | 14 类计数在总量和父线位置核对；126,000 次相等，缺失计数为零 |
| 精选原图/参考广告/alpha JPG 逐字节一致 | 6 对相同 |
| 所有输入均有本帧结果，无失败、无丢帧 | 4800 次 API 调用，零失败、零丢帧 |

反向复验另有 480 帧通过相同 strict audit：212 个执行源与同一本机原生二进制一致，独占/并发与 2/3 进程四路的完整输入、输出、工作量计数一致，50,400 次计数相等，无缺失计数，6 对精选 JPG 相同，零失败、零丢帧。两批分别保留，不跨批声称逐帧输入相同。

主测和复验各自的两组几何和 alpha 逐字节一致，因此保留相同的合成效果和逐帧输出变化；这不是新的草皮破损分割改进，也不证明真实比赛上的白线真值精度。精选广告覆盖全图，仅用于检查保护差异，不是生产广告版位。

## 完整同步延迟

以下单位均为 ms。均值、P95、P99、最大值、达到或超过 10 ms 的比例及连续慢帧均由完整逐帧记录计算，慢帧连续性按源 `input_seq` 排列，不按线程完成顺序排列。

### 主测：600 帧/视野

| 视野 | 每帧观察进程 | 调用方式 | 均值 | P95 | P99 | 最大 | ≥10 ms | 最长连续慢帧 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 单线 | 2 | 独占 | 5.944 | 6.478 | 6.909 | 9.681 | 0/600（0.00%） | 0 |
| 单线 | 3 | 独占 | 5.401 | 6.330 | 6.784 | 7.244 | 0/600（0.00%） | 0 |
| 单线 | 2 | 四线程突发 | 6.798 | 8.053 | 8.900 | 10.750 | 2/600（0.33%） | 2 |
| 单线 | 3 | 四线程突发 | 6.636 | 7.500 | 7.810 | 8.896 | 0/600（0.00%） | 0 |
| 双线 | 2 | 独占 | 8.096 | 8.689 | 9.062 | 9.864 | 0/600（0.00%） | 0 |
| 双线 | 3 | 独占 | 8.105 | 8.739 | 8.966 | 9.913 | 0/600（0.00%） | 0 |
| 双线 | 2 | 四线程突发 | 8.930 | 9.787 | 10.906 | 11.507 | 20/600（3.33%） | 2 |
| 双线 | 3 | 四线程突发 | 8.969 | 9.867 | 10.720 | 11.980 | 24/600（4.00%） | 3 |

主测单线在 3 进程下的均值、P95、P99 和最大值均较低，并发均值减少约 2.4%，P95 减少约 6.9%。双线并发均值变化为 +0.038 ms（约 +0.43%），P95 为 +0.080 ms（约 +0.82%），但 P99 略降；不能把这种小而混合的变化称为已证明的稳定加速或退化。两种配置的双线并发 P99 仍超过 10 ms。这些主测结果全部保留，另用下列固定反向复验检验选择。

### 固定反向复验：240 帧/视野

复验执行顺序为 3 进程单线/双线，随后 2 进程双线/单线。下表为这两组内部配对，未与 600 帧主测合并。

| 视野 | 每帧观察进程 | 调用方式 | 均值 | P95 | P99 | 最大 | ≥10 ms | 最长连续慢帧 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 单线 | 2 | 独占 | 5.857 | 6.347 | 6.725 | 7.056 | 0/240（0.00%） | 0 |
| 单线 | 3 | 独占 | 5.413 | 6.149 | 6.883 | 7.344 | 0/240（0.00%） | 0 |
| 单线 | 2 | 四线程突发 | 6.766 | 7.811 | 8.470 | 8.933 | 0/240（0.00%） | 0 |
| 单线 | 3 | 四线程突发 | 6.598 | 7.461 | 7.904 | 8.063 | 0/240（0.00%） | 0 |
| 双线 | 2 | 独占 | 8.074 | 8.631 | 9.152 | 9.176 | 0/240（0.00%） | 0 |
| 双线 | 3 | 独占 | 8.138 | 8.772 | 9.410 | 9.934 | 0/240（0.00%） | 0 |
| 双线 | 2 | 四线程突发 | 9.003 | 9.896 | 10.452 | 11.394 | 9/240（3.75%） | 1 |
| 双线 | 3 | 四线程突发 | 8.960 | 9.853 | 10.457 | 11.026 | 10/240（4.17%） | 2 |

反向复验的单线并发均值减少约 2.5%，P95 减少约 4.5%，与主测方向一致；双线并发均值为 −0.044 ms（约 −0.49%）、P95 为 −0.042 ms（约 −0.43%），与主测的小幅变化方向相反。复验确认单线全部仍走块组并行，2/3 个进程实际参与；双线全部走父线并行，两配置仍只有两个进程实际参与。

### 主测阶段与启动资源

四线程突发的阶段均值如下，单位 ms。调用端往返已经包含下方 worker 阶段；观察池 IPC 及合并也嵌套在观察内，不能重复累加。

| 阶段 | 单线 2 进程 | 单线 3 进程 | 双线 2 进程 | 双线 3 进程 |
|---|---:|---:|---:|---:|
| 调用端输入复制 | 0.819 | 0.775 | 0.758 | 0.763 |
| 调用端槽位入口等待 | 0.161 | 0.164 | 0.203 | 0.214 |
| 其中：槽位锁等待 | 0.136 | 0.140 | 0.178 | 0.190 |
| 其中：槽位容量等待 | 0.000 | 0.000 | 0.000 | 0.000 |
| 调用端 worker 往返 | 5.590 | 5.482 | 7.679 | 7.706 |
| 调用端结果数组复制 | 0.087 | 0.060 | 0.131 | 0.125 |
| worker 观察 elapsed（扣显式资源等待） | 4.197 | 4.146 | 5.910 | 5.960 |
| 其中：观察池 IPC wall | 3.467 | 3.415 | 5.843 | 5.893 |
| 其中：帧进程合并拟合 | 0.578 | 0.576 | — | — |
| worker 投影 | 0.519 | 0.518 | 0.556 | 0.553 |
| worker 位置修正 | 0.073 | 0.072 | 0.182 | 0.177 |
| worker alpha 栅格化 | 0.209 | 0.207 | 0.328 | 0.326 |

— 表示该路径没有记录此字段，不当作零。双线的父线完整拟合在观察进程内完成，表中没有单独的帧进程合并计时。上述 elapsed 均包含实际调度影响，不是纯 CPU 时间。

启动及 metadata-only 输入准备单独记录如下，表中“独占/并发”各指一个独立实例的启动 wall time，不是逐帧耗时。

| 视野 | 每帧观察进程 | 启动 wall：独占/并发 ms | 其中进程启动：独占/并发 ms | 其中输入准备：独占/并发 ms | 每实例帧/观察进程数 |
|---|---:|---:|---:|---:|---|
| 单线 | 2 | 523.2/518.3 | 432.2/436.0 | 81.9/81.7 | 4/8 |
| 单线 | 3 | 559.0/530.4 | 475.7/459.3 | 82.6/70.5 | 4/12 |
| 双线 | 2 | 507.2/504.8 | 437.4/433.0 | 69.3/71.2 | 4/8 |
| 双线 | 3 | 540.4/537.5 | 460.1/463.6 | 73.5/73.3 | 4/12 |

所有主测实例的共享缓冲记录均为 232,243,200 字节（约 221.48 MiB），其中共享输出容量为 199,065,600 字节（约 189.84 MiB）。内层观察借用共享输入，因此增加观察进程没有增加这里记录的共享输入/输出容量；额外解释器、私有工作区、进程常驻内存和已返回数组不包含在此数值中，未测得整棵进程树 RSS，不能据共享容量相同宣称总内存不变。进程数统计不含调用方主进程；本评测为独占与并发分别创建实例，业务一般只持有对应模式的一个实例。输入准备没有处理图像或进行 LSD 观察。

## 与已有三线结果的关系

此前 2026-10-31 的三线验证使用 `projection_jitter` 合成全景、每配置 600 帧；本轮单/双线使用 `zoom_cut_occlusion` 的裁剪视野，运行日期也不同。三线实验中，四线程突发的 2/3 观察进程均值分别为 10.517/8.232 ms，P95 为 11.500/9.664 ms，P99 为 12.041/10.146 ms，≥10 ms 为 510/600 与 10/600。完整数据见[三线说明](THREE_LINE_PERFORMANCE.md)及[原始摘要](../outputs/three_line_runtime/summary.json)。

这些旧三线数字只说明该三线输入下增加观察进程的效果。不能将它们与本轮单/双线数字作同场景的线数归因，也不能据三线收益直接推荐所有视野都使用 3 个进程。四个完整帧进程配置下，观察进程上限从 8 增至 12；实际使用、启动和资源成本需要与常见视野的完整延迟一起衡量。

## 推荐结论

对于本机 i9-14900KF、4 个常驻独立帧进程、`auto`、块组大小 2、`minimal` 和原生后端的配置，推荐在创建实例时显式设置 `observer_workers=3`、`observer_execution="process"`，其余参数保持本轮设置。单线在主测与反向复验的并发均值均改善约 2.4–2.5%，P95 均改善；双线并发均值/P95 主测略增、复验略降，幅度均小于 1%，未观察到这两项的可重复明显退化；这不代表所有尾指标都没有代价，见下文慢帧记录。结合此前三线任务可分别交给三个进程的收益，3 是这台机器当前更合适的统一显式配置。

这个选择有可见代价：双线独占的 3 进程均值在主测、复验分别增加 0.0095、0.0642 ms，P95 分别增加 0.0498、0.1410 ms；不是完全没有变化。四帧实例的观察进程从 8 增至 12，启动与私有工作区成本也需计入部署预算。若业务更重视双线独占的少量延迟或常驻资源，2 进程仍是保留的有效配置。

长尾不能概括为全部改善。主测双线并发在 3 进程下 P99 较低，但 ≥10 ms 数从 20/600 增至 24/600，最长连续慢帧从 2 增至 3；反向复验双线并发 P99 略高，慢帧从 9/240 增至 10/240，最长 run 从 1 增至 2。单线独占复验的 3 进程 P99/最大值也略高于 2 进程。所有这些样本都保留；两次配对验证不能建立严格的因果长尾保证，更不能从 P95 宣称每帧均低于 10 ms。

推荐范围只覆盖上述硬件、配置与本轮中线/右侧组合的合成验证，不能直接外推所有真实场况或其他 CPU。没有按未知的直播视野占比计算一个精确的综合加速百分比。构造器兼容默认值保持原样，核心算法、同步接口和已冻结的历史版本均未修改；已有进程池的参数应在收齐在途调用后关闭并重建。

## 证据位置与复现

主测资料已保存并严格核对：

- [预定主测与反向复验方案](../outputs/observer_workers_common/PLAN.md)。
- [主测并排审核页](../outputs/observer_workers_common/comparison/index.html)、[strict audit](../outputs/observer_workers_common/comparison/audit.json)、[详细摘要](../outputs/observer_workers_common/summary.json)、[离线摘要工具](../outputs/observer_workers_common/summarize.py)。
- 2 观察进程：[汇总](../outputs/observer_workers_common/observers2/report.json)、[执行起点](../outputs/observer_workers_common/observers2/execution_start.json)；单线[报告](../outputs/observer_workers_common/observers2/synthetic_1920x1080_one_line/report.json)/[逐帧](../outputs/observer_workers_common/observers2/synthetic_1920x1080_one_line/frames.jsonl)，双线[报告](../outputs/observer_workers_common/observers2/synthetic_1920x1080_two_line/report.json)/[逐帧](../outputs/observer_workers_common/observers2/synthetic_1920x1080_two_line/frames.jsonl)。
- 3 观察进程：[汇总](../outputs/observer_workers_common/observers3/report.json)、[执行起点](../outputs/observer_workers_common/observers3/execution_start.json)；单线[报告](../outputs/observer_workers_common/observers3/synthetic_1920x1080_one_line/report.json)/[逐帧](../outputs/observer_workers_common/observers3/synthetic_1920x1080_one_line/frames.jsonl)，双线[报告](../outputs/observer_workers_common/observers3/synthetic_1920x1080_two_line/report.json)/[逐帧](../outputs/observer_workers_common/observers3/synthetic_1920x1080_two_line/frames.jsonl)。

反向顺序复验单独保留，未覆盖主测：

- [反向复验并排审核页](../outputs/observer_workers_common/reverse_repeat/comparison/index.html)、[strict audit](../outputs/observer_workers_common/reverse_repeat/comparison/audit.json)、[完整摘要](../outputs/observer_workers_common/reverse_repeat/summary.json)。
- 3 观察进程先运行：[汇总](../outputs/observer_workers_common/reverse_repeat/observers3/report.json)、[执行起点](../outputs/observer_workers_common/reverse_repeat/observers3/execution_start.json)；单线[报告](../outputs/observer_workers_common/reverse_repeat/observers3/synthetic_1920x1080_one_line/report.json)/[逐帧](../outputs/observer_workers_common/reverse_repeat/observers3/synthetic_1920x1080_one_line/frames.jsonl)，双线[报告](../outputs/observer_workers_common/reverse_repeat/observers3/synthetic_1920x1080_two_line/report.json)/[逐帧](../outputs/observer_workers_common/reverse_repeat/observers3/synthetic_1920x1080_two_line/frames.jsonl)。
- 2 观察进程后运行：[汇总](../outputs/observer_workers_common/reverse_repeat/observers2/report.json)、[执行起点](../outputs/observer_workers_common/reverse_repeat/observers2/execution_start.json)；单线[报告](../outputs/observer_workers_common/reverse_repeat/observers2/synthetic_1920x1080_one_line/report.json)/[逐帧](../outputs/observer_workers_common/reverse_repeat/observers2/synthetic_1920x1080_one_line/frames.jsonl)，双线[报告](../outputs/observer_workers_common/reverse_repeat/observers2/synthetic_1920x1080_two_line/report.json)/[逐帧](../outputs/observer_workers_common/reverse_repeat/observers2/synthetic_1920x1080_two_line/frames.jsonl)。

在仓库根目录使用新的输出目录顺序运行，避免两组性能测量互相竞争：

```text
python scripts/benchmarks/benchmark_independent_latency.py --output outputs/observer_workers_trial/observers2 --suites synthetic --views one two --case zoom_cut_occlusion --live-frames 600 --warmup-frames 18 --width 1920 --height 1080 --fps 30 --seed 20261030 --backend native --observer-workers 2 --observer-execution process --callers 4 --prepare-inputs --review --core-options-json '{"independent_workers":4,"observer_granularity":"auto","tile_group_size":2,"diagnostics_level":"minimal","raster_backend":"native","observer_options":{"backend":"native","compute_uncertainty":false}}'
```

第二组保持其余参数相同，改为 `--observer-workers 3 --views two one`、新的 `--output outputs/observer_workers_trial/observers3`，并增加 `--reference-records outputs/observer_workers_trial/observers2`。两组结束后执行：

```text
python scripts/audits/audit_independent_latency.py --baseline outputs/observer_workers_trial/observers2 --optimized outputs/observer_workers_trial/observers3 --output outputs/observer_workers_trial/comparison
```

反向复验使用相同 JSON 配置和其余生成参数，单独运行以下两组，不与主测并行：

```text
python scripts/benchmarks/benchmark_independent_latency.py --output outputs/observer_workers_trial/reverse_repeat/observers3 --suites synthetic --views one two --case zoom_cut_occlusion --live-frames 240 --warmup-frames 18 --width 1920 --height 1080 --fps 30 --seed 20261030 --backend native --observer-workers 3 --observer-execution process --callers 4 --prepare-inputs --review --core-options-json '{"independent_workers":4,"observer_granularity":"auto","tile_group_size":2,"diagnostics_level":"minimal","raster_backend":"native","observer_options":{"backend":"native","compute_uncertainty":false}}'
```

随后运行 2 进程并参考同一批 240 帧记录：

```text
python scripts/benchmarks/benchmark_independent_latency.py --output outputs/observer_workers_trial/reverse_repeat/observers2 --suites synthetic --views two one --case zoom_cut_occlusion --live-frames 240 --warmup-frames 18 --width 1920 --height 1080 --fps 30 --seed 20261030 --backend native --observer-workers 2 --observer-execution process --callers 4 --prepare-inputs --review --reference-records outputs/observer_workers_trial/reverse_repeat/observers3 --core-options-json '{"independent_workers":4,"observer_granularity":"auto","tile_group_size":2,"diagnostics_level":"minimal","raster_backend":"native","observer_options":{"backend":"native","compute_uncertainty":false}}'
python scripts/audits/audit_independent_latency.py --baseline outputs/observer_workers_trial/reverse_repeat/observers3 --optimized outputs/observer_workers_trial/reverse_repeat/observers2 --output outputs/observer_workers_trial/reverse_repeat/comparison
```

240 帧对照只能在这两组内部配对，不拿 600 帧主测作 reference。离线摘要工具也需保持实际顺序；以下命令用于生成各自已有完整报告和 strict audit 的新复现实验目录摘要：

```text
python outputs/observer_workers_common/summarize.py --root outputs/observer_workers_trial --before observers2 --after observers3
python outputs/observer_workers_common/summarize.py --root outputs/observer_workers_trial/reverse_repeat --before observers3 --after observers2
```

其中 primary 的 before/after 默认也是 observers2/observers3，reverse_repeat 必须显式指定 before3/after2。摘要中的 `changes_after_minus_before` 方向随之改变，不能把两份差值未经换向直接比较。

测量使用的 Python、NumPy、OpenCV、CPU、源指纹及原生构建以本轮 `execution_start.json` 和报告为准。已有历史结果不覆盖，默认参数也不因执行测量而修改。
