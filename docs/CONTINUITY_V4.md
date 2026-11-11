# 白线连续性与时序修复 v4

本轮保留 `weak-line-v3` 标签及 `white_line/baselines/weak_v3/` 冻结源码，默认只调整运动对齐后的像素历史。可选的 `robust_weak` 空间增强单独评估、显式启用。检测、几何观测、关联和相机运动估计保持不变。

默认采用 v3 空间判定，是因为更积极的背景估计和弱线接纳并未在所有场景中同时改善断裂、误检和抖动。增强输出更连续时也可能变宽或包含错误像素，不能宣称普遍更稳定或更准确。默认冷启动的空间像素证据与冻结 v3 对齐；时序修复只有在存在有效历史时才可能改变输出。

## 接口与默认配置

```python
from white_line.baselines.weak_v3.tracker import TemporalLineTracker as WeakV3Tracker
from white_line.tracker import TemporalLineTracker

baseline = WeakV3Tracker()
current = TemporalLineTracker()  # visibility_background_mode="v3"
robust = TemporalLineTracker(visibility_background_mode="robust_weak")
spatial_only = TemporalLineTracker(visibility_mode="soft_spatial")
```

`visibility_background_mode` 只选择自动构建的空间证据估计器，合法值为 `v3` 和 `robust_weak`。传入 `visibility_estimator` 时保留该实例及其配置。原有 `visibility_mode="legacy"` 继续走早期硬条带路径，不构建软证据估计器；它与背景模式 `v3` 含义不同。

默认配置见 [visibility_soft.json](../configs/visibility_soft.json)，可选空间增强见 [visibility_robust_weak.json](../configs/visibility_robust_weak.json)。两份配置只在 `visibility_background_mode` 上不同，均保持：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `pixel_history_ms` | 90 ms | 历史置信度指数衰减时间常数 |
| `pixel_on_threshold` / `pixel_off_threshold` | 0.58 / 0.42 | 新像素接纳与已显示像素保留门槛 |
| `pixel_max_weak_ms` | 100 ms | 缺乏充分当前结构确认时的弱证据保留上限 |
| `pixel_pending_confirm_ms` | 60 ms | 新弱线确认所需的最短观察跨度 |
| `pixel_pending_min_motion_quality` | 0.65 | 连续弱线确认的最低运动质量 |

配置是可复用的构造参数，评估脚本按方法名构造对应版本，不会自动读取这两份 JSON。业务接入可显式读取 `config["tracker"]` 并传给 `TemporalLineTracker(**config["tracker"])`。

## 时序修复

### 亚像素可见支持

保留运动回投后最近邻采样的历史可见支持，同时用双线性可见占比至少 0.5 的位置补足半像素缺口。单独替换成双线性占比会侵蚀某些斜线角落：最近邻仍选中有效白线像素，但该像素占双线性采样的比例可能小于一半。两种支持的并集保留该路径，并修复最近邻在半像素位置依坐标奇偶产生的缺口。

该支持始终与当前正分数、`eligible` 和扩展搜索区域取交集，不是对上一帧 mask 执行膨胀或填洞。无历史支持的新强像素继续立即接纳，不受低分历史拖慢。

### 弱证据年龄与确认状态

历史弱证据年龄改为双线性采样后，按有效可见占比归一化。否则边缘附近的历史零值会降低年龄，使同一像素反复变“年轻”，错误延长保留时间。

新的弱结构仍需当前分数至少 0.42、结构支持至少 0.6、至少 3 次观察且跨度达到 60 ms；未成熟状态的历史覆盖要求仍为 0.75。已确认且上一帧可见的状态，可以在当前结构继续成立时通过至少 0.5 的覆盖续证，减少细线经过半像素位置时重新等待确认。

已成熟状态遇到小幅门槛波动时，允许短暂迟滞：当前分数至少为 `0.9 * off_threshold`、结构支持至少为 `0.75 * pending_structure_threshold`，累计波动时长最多 100 ms。正常结构证据重新成立才重置该时长；持续低于确认门槛不会无限续存。`PendingEvidence.lapse_ms` 只在需要此状态时分配，避免普通路径增加一张完整浮点图。

结构支持为零时立即清除待确认状态，已显示像素回到有时限的普通弱证据保留。当前分数为零、当前不合格或显式遮挡时立即移除像素；测量未知、切镜、长间隔和重置清空像素历史。tracker 也独立清理遮挡位置的年龄、观察次数与 `lapse_ms`，即使自定义估计器忽略遮挡参数，也不会把残留状态插值到邻近像素。

## 可选空间增强

`SoftVisibilityEstimator(background_mode="v3")` 保留冻结 v3 的背景和结构判定。`background_mode="robust_weak"` 用不超过 2 px 间距的侧背景剖面、3×3 中值采样，以及双侧均有效时的背景上包络处理亮暗交界。强上下文仍保留 v3 横向样本；上下文与严格门槛的比值从 1 到 2 时，通过 smoothstep 连续混合强、弱路径。弱门槛截断后也应用几何软惩罚，避免远离中心的弱像素绕开约束。保留原有 75% 结构支持要求，未启用更宽松的 4/6 采样接纳。未知和遮挡边界使用精确采样回退。

几何仍只提供扩展搜索范围和软约束，最终必须存在当前图像证据。单元测试验证默认空间路径在七图、三种几何不确定性下的置信度、搜索区、资格图和结构支持与冻结 v3 完全相同。

空间增强不包含自动球员分割或学习模型，没有调用 NVIDIA GPU。未提供 `occlusion_mask` 时，白球衣、亮斑、其他标线与真正草地破损仍可能混淆。可选增强的召回、误检、真实暗洞和边缘变化应与默认版本分别报告。

## 复现

在仓库根目录激活安装好依赖的 Python 环境。输出路径必须不存在或为空；保留已有正式报告时，请将下列输出路径改为新的实验目录。

```powershell
python -m unittest discover -s tests -t . -v
python scripts/evaluation/run_visibility_compare.py --output outputs/continuity_v4/main --suites static synthetic derived weak --frames 40 --fps 30 --save-confidence-arrays
python scripts/evaluation/run_visibility_compare.py --output outputs/continuity_v4/fps25 --suites synthetic derived weak --frames 40 --fps 25 --seed 20261025
python scripts/evaluation/run_visibility_compare.py --output outputs/continuity_v4/fullhd --suites synthetic --cases pan_zoom --frames 60 --width 1920 --height 1080 --fps 30
python scripts/evaluation/run_visibility_stress.py --output outputs/continuity_v4/stress --frames 60
python scripts/evaluation/run_weak_holdout.py --output outputs/continuity_v4/holdout
```

正式产物集中在 `outputs/continuity_v4/`：

| 子目录 | 用途 |
|---|---|
| `main` | 7 张原图、原图派生连续帧，以及带真值的合成连续帧 |
| `fps25` | 25 fps 下的确认时长与连续帧对比 |
| `fullhd` | 1080p 完整 tracker 耗时与超出帧预算的情况 |
| `stress` | 同一受控几何扰动下的像素阶段分割敏感性 |
| `holdout` | 固定种子的静态弱线、暗洞、遮挡和无白线诊断 |

主评估中 `frozen_weak_v3` 是本轮主要基线，`new_soft` 是默认时序修复，`new_soft_spatial` 是默认空间消融，`new_robust` 是额外启用空间增强的版本；更早的 stage12 和 soft-v2 继续作为参照。

照片原图及其派生连续帧没有人工分割真值。沿线覆盖与最长空段只能描述输出，不等于召回率；运动对齐后的变化减少，也必须同时检查是否漏掉更多像素或留下错误区域。固定合成诊断集已在开发中查看，不能当成未见实拍测试。没有真实足球直播连续视频的验证时，不应声称已经达到直播部署要求。

耗时评估分别保留完整 tracker 与独立像素阶段，不能混为同一指标。完整 tracker 计时不包括解码、编码、显示和文件写入；是否满足 1080p 25/30 fps，以正式完整流程的分位耗时和超预算帧数判断。

## 本轮实测结论

2026-10-25，在同一 Windows 环境、Python 3.12.14、OpenCV 5.0.0、NumPy 2.5.2、OpenCV 单线程下顺序运行五组测试。各方法接收相同图像；自动跟踪组不向 tracker 提供已知运动或真值遮挡，已知运动只用于事后对齐评价。受控压力组单独标明提供已知运动。下面的抖动为运动对齐后、共同可见区域内的 XOR/union，越低越好；不应跨不同数据集比较绝对大小。

本轮是小幅时序修复和可选实验模式，尚未解决长距离断裂，也没有达到 1080p 实时要求。默认版与 v3 的七张静态图逐像素相同；改善只能来自连续帧历史。可选增强的收益因场景变化，因此不默认启用。

### 七图及照片派生连续帧

[七图完整叠加、二值 mask 与局部放大](../outputs/continuity_v4/main/review/index.html) 保留原图和六种方法的原始输出。重点四列展示原图、v3、**可选 robust**、差异；绿色为新增、紫色为移除。默认版静态结果等于 v3，不能把 robust 的新增像素理解成默认版效果。

| 照片简称 | 30 fps v3 抖动 | 默认 v4 | 可选 robust |
|---|---:|---:|---:|
| 18075 | 0.054774 | 0.054690 | 0.056726 |
| 5D | 0.189119 | 0.186455 | 0.185726 |
| 7AD | 0.068266 | 0.068977 | 0.068257 |
| 8AA | 0.086425 | 0.084572 | 0.083803 |
| A5F | 0.080599 | 0.080551 | 0.080760 |
| A950 | 0.047718 | 0.047685 | 0.048480 |
| 六条有效序列的算术平均 | 0.087817 | 0.087155 | 0.087292 |

默认版五条改善、一条回退，平均下降 **0.75%**；robust 三条改善、三条回退，平均下降 **0.60%**。每条有效序列均为 40/40 帧非空、39/39 对可评分。模糊图 `2222222` 三版仍为 0/40 帧有效输出，39 对缺失，抖动为 null，不能算作“稳定”。默认 7AD 的平均最长输出空段从 7.45 增至 7.975 px；空间断裂没有普遍改善。

25 fps 补充组使用另一种子 20261025，所以同时改变了帧率与扰动样本，不是单独的帧率消融。六条照片序列平均抖动 v3 **0.091178**、默认 **0.089580**、robust **0.090082**；默认六条均改善，平均下降 **1.75%**，robust 四好两差。所有方法该组 11 条 ROI 序列均未超过 40 ms/帧，不能推导为整幅 1080p 达标。

### 有真值的弱线连续帧

| 诊断指标 | v3 | 默认 v4 | 可选 robust |
|---|---:|---:|---:|
| 30 fps 微平均 IoU | 59.076% | 59.079% | 59.586% |
| 30 fps FP 像素总数 | 3,627 | 3,610 | 3,573 |
| 30 fps 对齐抖动 | 0.038282 | 0.038433 | 0.034450 |
| 30 fps 平均最长真值缺口 | 21.400 px | 21.400 px | 21.375 px |
| 25 fps 微平均 IoU | 59.915% | 59.946% | 60.341% |
| 25 fps FP 像素总数 | 3,749 | 3,767 | 3,824 |
| 25 fps 对齐抖动 | 0.041652 | 0.041080 | 0.044559 |
| 25 fps 平均最长真值缺口 | 16.600 px | 16.600 px | 16.725 px |

robust 在 30 fps 弱线组抖动下降 **10.01%**，在 25 fps 补充组却增加 **6.98%**；两组最长缺口均没有实质改善。30 fps robust 的真阳性增加 149、假阳性减少 54，但只有局部弱证据改善。不能据此声称解决草地破损、遮挡或不同场况下的连续性。其他三个小尺寸合成场景的 IoU 变化很小，三版空白 GT 帧的误检像素均为 0。

### 1080p 完整 tracker 耗时

单条强白线平移/缩放合成序列，1920×1080、60 帧、30 fps 时间戳，CPU 测量。未包含视频 I/O，也未使用 GPU。

| 指标 | v3 | 默认 v4 | 可选 robust |
|---|---:|---:|---:|
| 总耗时均值 | 48.64 ms | 53.54 ms | 56.72 ms |
| 总耗时 P95 | 52.99 ms | 56.23 ms | 60.98 ms |
| 可见像素阶段均值 | 27.74 ms | 31.64 ms | 35.32 ms |
| 超过 33.33 ms | 59/60 | 59/60 | 60/60 |
| 超过 40 ms | 59/60 | 59/60 | 59/60 |
| 微平均 IoU | 99.168% | 99.161% | 99.151% |

默认比 v3 平均慢约 **10.1%**；本组抖动、沿线覆盖与最长缺口三版相同。当前主要新增成本在像素历史采样与融合，不能以 ROI 测试或独立像素阶段的速度代替整帧预算。下一步需要限制历史数组的有效计算范围，并以真实连续视频验证收益；这不是本轮已经完成的优化。

## 报告与完整性

受控几何扰动组中，v3、默认和 robust 的对齐抖动均为 0.00181333，平均最长真值缺口均为 1.333 px，没有获得额外连续性收益。v3 / 默认 / robust 的像素阶段均时为 4.253 / 4.529 / 5.334 ms，此为 512×384 的独立像素阶段，不是完整 tracker。

40 次种子试验、五档对比度的静态诊断中，默认空间版计数与 v3 完全相同。robust 在对比度 6 / 9 / 15 的召回率分别从 26.66% / 64.87% / 89.55% 增至 28.43% / 67.40% / 90.37%。代价是无白线组 FP 从 43 增至 47，高对比度 25 组 FP 从 116 增至 126；显式遮挡区域 FP 均为 0。这里已提供解析几何和遮挡，不能当作自动检测和语义遮挡效果。

- [30 fps 七图与连续帧报告](../outputs/continuity_v4/main/index.html)、[完整汇总 JSON](../outputs/continuity_v4/main/report.json)。
- [25 fps 补充报告](../outputs/continuity_v4/fps25/index.html)、[1080p 报告](../outputs/continuity_v4/fullhd/index.html)。
- [受控几何扰动报告](../outputs/continuity_v4/stress/report.json)、[压力回放](../outputs/continuity_v4/stress/comparison.mp4)、[静态弱线诊断](../outputs/continuity_v4/holdout/report.json)。
- [156 项测试日志](../outputs/continuity_v4_tests.txt)；[主报告产物核验](../outputs/continuity_v4/main/artifact_checks.json)、[25 fps 核验](../outputs/continuity_v4/fps25/artifact_checks.json)、[1080p 核验](../outputs/continuity_v4/fullhd/artifact_checks.json)。
- [压力组核验](../outputs/continuity_v4/stress/artifact_checks.json)、[原始压力 mask 数组](../outputs/continuity_v4/stress/exact_masks.npz)、[静态诊断核验](../outputs/continuity_v4/holdout/artifact_checks.json)。

三份冻结快照的 SHA256 已核对；本轮 frozen v3 的七张静态 mask 与原先发布的 v3 PNG 字节一致。默认版静态 mask 与置信度 PNG 也与 frozen v3 一致。逐方法的源输入哈希、几何条带、二值 mask、置信度格式及已保存 float32 数组、视频帧数和本地报告链接均经过核验。

首次远端 CI 暴露了既有测试在 Windows 8.3 临时路径下的别名比较问题。后续提交只规范化测试中的路径：图像发现用例遵循公共入口已经 resolve 的调用方式，视频 mock 在比较两侧均 resolve。在本机真实 8.3 别名下复现并验证修复，生产算法和正式评估源码哈希不变；[修复后的完整测试日志](../outputs/continuity_v4_ci_tests.txt) 单独保留。`continuity-v4` 标签仍指向最初算法与评测提交，main 包含后续 CI 测试修正。

压力报告本轮修正了抖动评分域，并新增缺失输出统计。只能比较该报告内同步重跑的 frozen v3 与当前版本，不将其数值直接与旧压力报告相减。仓库只提交报告引用的精选媒体及统计，完整逐帧缓存由复现命令重建；核验记录描述的是提交前的完整本地运行。
