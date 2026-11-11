# 严格几何保护与独立逐帧有限校正

`FullLineSegmenter` 现在默认只保护校正后的有限几何条带，不在宽度外增加安全边距、外羽化或端点延长；独立模式将图像观察产生的位置/方向校正限制在当前投影附近。外部端点、像素线宽、同步调用与返回类型不变。

修改前完整基线为提交 `d39e108`，标签 `protection-band-baseline-d39e108`。历史报告仍记录当时的 expanded 保护与旧单帧校正，不能直接当作本次 strict 默认配置的测量结果。

首轮 strict 试验使用 2px/一倍线宽、全范围 tanh 压缩，源码检查点为 `35d0c8b`。它暴露了对准确观察的欠修正，已保留原始结果并调整当前默认；下文的 4px/两倍线宽和分段尾部是修正后的配置，不把首轮报告冒充它的结果。

## 默认配置及兼容范围

```python
from white_line.full_line import FullLineSegmenter

core = FullLineSegmenter(
    protection_policy="strict",
    margin_px=0.0,
    feather_px=0.0,
    end_margin_px=0.0,
    inside_feather_px=0.0,
    independent_correction_px=4.0,
    independent_correction_width_ratio=2.0,
)
```

| 参数 | 当前 `FullLineSegmenter` 默认值 | 含义 |
|---|---:|---|
| `protection_policy` | `"strict"` | 相对于最终几何条带约束 alpha 支撑范围。 |
| `margin_px` | `0` | 法向外扩边距；strict 要求为零。 |
| `feather_px` | `0` | 外部羽化；strict 要求为零。 |
| `end_margin_px` | `0` | 有限端点外延；strict 要求为零。 |
| `inside_feather_px` | `0` | 向条带内部的可选过渡宽度；零表示几何内完整保留。 |
| `independent_correction_px` | `4` | 独立模式相对本帧投影的校正上限之一；0 为纯投影，`None` 使用旧单帧校正。 |
| `independent_correction_width_ratio` | `2` | 上限同时受可见子段像素宽度比例约束，必须为正有限数。 |

这些是核心构造参数，不是 `process_projected()` 的逐帧字段。要改变配置，先停止提交并收齐请求，再重建实例；包装器的两模式空闲切换方式保持不变。并行帧工作进程会继承这些参数。

**默认变化只针对 `FullLineSegmenter`。** 独立函数 `white_line.protection.protection_alpha()` 和旧 `ProtectedWhiteLineSegmenter` 保留 expanded 默认行为。独立函数显式使用 strict 时，也必须传入三项零外扩参数；不要只写 `policy="strict"` 却保留函数的旧边距默认值。

```python
alpha = protection_alpha(
    roi_shape, local_geometry,
    policy="strict",
    margin_px=0.0, feather_px=0.0, end_margin_px=0.0,
    inside_feather_px=0.0,
)
```

## 几何支撑与向内过渡

以当前输出几何 `p0 → p1` 为轴，令 `s` 是像素沿轴距离，`n` 是法向距离，`L` 是有限长度，`w(s)` 是两端输入宽度之间的线性插值。strict 的范围为：

```text
0 <= s <= L
abs(n) <= w(s) / 2
```

采用整数像素中心进行判定，不做像素面积覆盖积分。默认 `inside_feather_px=0` 时，范围内像素中心的 alpha 为 1，范围外为 0。ROI bbox 可以为了采样、偏移和输出存储保留上下文，bbox 内的其他像素仍为零；bbox 大于条带不表示增加了保护。

可选 `inside_feather_px=0.5` 在条带内部边缘用 smoothstep 从 0 过渡到 1，范围外仍为零；端点附近也向内部过渡。它不会为极细或极短条带额外拓宽来制造不透明核心。细线可能没有足够的完整保护区域，广告就可能进入仍有白漆的边缘，所以向内抗锯齿是消融选项，**不作为默认值**。

这里的“范围外为零”相对于**校正后的 `protection_geometry`**，不是相对于原始投影或真实白漆。位置修正后，条带可以离开原始投影范围；相机误差、错误观察或宽度投影偏小也可能使真实漆边位于几何之外。strict 消除额外几何膨胀，不等于从图像中识别了所有白漆。

最终 `protection_alpha` 不根据绿色、白色或泥土颜色再次筛选，不乘 `visible_mask`。损坏、泥土和缺漆区域只要位于条带内，默认仍保留其当前原图颜色；它们不会被涂白。草地槽可能变窄，但不会因为使用 strict 自动消失。

## 独立模式：以本帧投影为锚的有限修正

独立模式继续只读取本帧，不保存位置历史，不计算上一帧速度，也不依赖到达顺序。观察仍来自整条父线的分块 LSD、像素证据与稳健拟合；新的限制发生在将观察修正应用于规定子段时。

1. 没有有效观察几何时使用本帧投影。
2. 将观察置信度 `q` 映射为连续权重：`u=clip((q-0.15)/0.45,0,1)`，`weight=u*u*(3-2*u)`。在 0.15 处从零开始，0.6 起为 1，减轻旧单帧 0.25 接受门限附近的开关变化。它不会放宽 LSD 自身的图像验证。
3. 从父线拟合获得刚性平移、旋转，以子段中心为参考。子段长度和两端投影宽度不变。
4. 定义上限 `C=min(max_offset_px, independent_correction_px, independent_correction_width_ratio * W_visible)`。`W_visible` 使用可见子段两锚点处较小的投影宽度；父线离屏远端的更大宽度不会放大这个上限。
5. 以 `B=norm(shift)+R*abs(angle)` 保守约束整个子段足迹，`R=0.5*hypot(child_length,max_endpoint_width)`，包含旋转引起的边缘位移，而不只限制中心或两个端点。
6. 令 `knee=0.75*C`。当 `B<=knee`，`amplitude=B`；超过时，`amplitude=knee+(C-knee)*tanh((B-knee)/(C-knee))`。非零 `B` 时统一缩放平移和旋转：`scale=weight*amplitude/B`；`C=0` 直接使用投影。高置信且处于线性区间的准确修正不被额外压小；上限附近的尾部连续趋近 C，避免硬截断切换。

默认上限不超过 4px，并受可见子段宽度两倍约束。实际 C 为 4px 时，3px 以内保持原始几何幅度，再乘置信权重；窄线或更小的 `max_offset_px` 会相应缩小上限和线性区间。该值限制的是**本帧校正相对本帧投影的位移足迹**；不能解释为相邻视频帧的运动上限。外部投影仍然可能抖动或因切镜跳变，拟合也可能切换到不同证据。没有历史的模式不能保证视觉上完全无抖动，也不能替外部相机系统消除尺度和位置误差。

`independent_correction_px=0` 只让最终位置使用纯投影，当前实现仍可运行父线观察以保留同一处理路径和诊断，不能据此假定 LSD 计算被跳过。`None` 关闭新的有限修正，恢复旧独立单帧位置门控/校正，便于兼容和消融。

有序模式保留原 EMA 或可选 adaptive 的位置更新和运动对齐逻辑，新的独立修正参数不改变该时序融合。两种模式默认都采用 strict 栅格；所以 ordered 的位置逻辑不变，也不表示它的默认 alpha 与旧版本相同。

### 诊断

父线诊断 `result.diagnostics["parents"][region_id]` 可检查：

- `independent_correction_limit_px`：本帧计算出的上限。
- `raw_correction_bound_px`、`applied_correction_bound_px`：原始和应用后的保守位移界。
- `correction_linear_range_px`：本帧保留原始几何幅度的区间上界，即 `0.75*C`。
- `confidence_weight`、`correction_scale`：置信权重与实际缩放。
- `observation_used`、`history_used`、`reason`：本帧观察和回退说明；独立模式没有历史使用。

顶层诊断记录 `protection_policy`、`inside_feather_px` 和独立校正配置；区域 `diagnostics["protection"]` 记录保护策略、外边距和羽化设置。`protected` 状态只表示可以生成保护，不保证 LSD 在本帧测量成功。

## 广告合成：不再次扩大白线保护

保持 ROI alpha 值与坐标不变。白线保护与外部完整前景 alpha 按 max 合并；前景位于白线之外仍然应受保护，因此合并后的总保护范围不必等于白线范围。

```python
renderer = make_protection_renderer(owner, base_options, device="cuda:0")
output = render_with_protection(
    renderer, current_frame_ad_data, frame_bgr, imgs_raw,
    result.regions,
    foreground_items=current_foreground_items,
    reject_repeated=True,
)
```

工厂内部固定 `mask_radius=0`；不要给工厂重复传这个参数。`render_with_protection()` 也检查 renderer 的 mask 半径为零，避免对 strict 条带再次膨胀或模糊。保留原系统相机/广告回调，按源帧顺序串行更新其渲染历史。

`attach_protection(..., reject_repeated=True)` 与上面 helper 的同名选项可为返回字典添加标记；后续误把该字典再送入开启保护的 helper 时会报错。即使改了 `frame_id`，标记仍会触发。该防护需要从首次 attachment 就启用；默认 `False` 保持旧字典结构兼容，也不会凭内容自动识别未标记的历史 mask。每帧仍应从本帧原始广告字典构造输入。

上述检查只约束数据流和几何支撑，不增加颜色阈值，不替代人物分割，不会重新识别哪些像素是白漆。

## 兼容旧版及原生后端

如需在当前实现上恢复旧 `FullLineSegmenter` 的保护和独立修正配置，应显式设置全部相关参数：

```python
legacy_compatible = FullLineSegmenter(
    protection_policy="expanded",
    margin_px=0.75,
    feather_px=1.0,
    end_margin_px=1.0,
    independent_correction_px=None,
)
```

只改 `protection_policy="expanded"` 不会自动恢复旧边距，因为当前构造的三个边距默认仍为零。严格对照历史版本优先使用基线标签或保存的源码快照；历史结果与来源 SHA 保留。

可选 C strict 栅格使用 ABI 1 的新增能力符号，ABI 数字不变不代表旧二进制已有该符号。更新源码后需显式重建并重新启动进程：

```text
python scripts/development/build_native_lsd.py
python -c "from white_line._native_lsd import backend_status; s=backend_status(); assert s['strict_raster_available'], s"
```

`raster_backend="native"` 明确要求当前策略的原生能力，缺少 strict 核时会报错；`"auto"` 在能力缺失时使用 Python strict 实现，不悄悄改回 expanded；`"python"` 不依赖原生构建。原生源码/二进制哈希和平台仍受 loader 校验，不在直播调用内编译。

## 对照协议与复现

新评测入口为 `scripts/evaluation/run_strict_band_compare.py`，实现位于 `experiments/evaluation/evaluate_strict_band.py`。相机参数估计不在测量范围；算法接收外部已算好的父/子段端点与线宽。保留 baseline、current，以及向内过渡和旧独立校正的消融。

| 方法 | 保护及独立修正 |
|---|---|
| `baseline` | `d39e108` 旧类的 expanded 默认和旧单帧修正。 |
| `current` | strict、内部完整保留、新的有限修正。 |
| `strict_inside_aa` | current 加 `inside_feather_px=0.5`，检查向内过渡的侵漆代价。 |
| `strict_unbounded` | strict 但 `independent_correction_px=None`；取消新增的 4px/两倍线宽限制，仍保留旧搜索域、观测门控及修正限制，名称不表示数学上的无限位移。 |

```text
python scripts/evaluation/run_strict_band_compare.py --frames 60 --width 1920 --height 1080 --backend native --ablations --video --output outputs/strict_band_release/comparison_v2
```

命令需要已经准备的基线源码快照，默认位置为 `outputs/strict_band_release/baseline/source_snapshot`；只有 Git 标签不会自动创建这个本地目录。换环境复现时按 `--help` 提供 `--baseline-snapshot` / `--baseline-manifest`，使用与 `d39e108` 一致的来源及校验清单，不拿当前源码冒充基线。Python 回退可显式选择 `--backend python`，输出到新的目录。

新机器可先从固定基线创建快照，再分别构建两套原生库：

```text
python scripts/benchmarks/benchmark_realtime.py --create-snapshot --baseline-ref protection-band-baseline-d39e108 --snapshot outputs/strict_band_release/baseline/source_snapshot --snapshot-manifest outputs/strict_band_release/baseline/snapshot_manifest.json
python outputs/strict_band_release/baseline/source_snapshot/scripts/development/build_native_lsd.py
python scripts/development/build_native_lsd.py
```

两次构建使用相同的本机兼容编译器和对应参数，分别针对各自目录的 C 源码；可用 `--compiler` 显式指定已有编译器。不要改写基线源码、不要用主仓新 C 源码给旧库编译，也不要直接拷贝其他 CPU 的 `--native-cpu` 二进制。构建后重新启动解释器，避免继续使用已加载的旧 DLL。

源码快照清单不包含 ignored 原生二进制；回放会另行记录和校验两侧实际源代码、二进制、构建 manifest 的 SHA，并在运行起止重新核对。本机旧库使用从基线时保留的构建，新库重编后新增 strict 栅格；LSD 源逻辑没有因此修改，但两侧二进制确实不同，耗时差不应表述为只有 Python 参数变化。

相关回归可单独运行：

```text
python -m unittest tests.geometry.test_strict_protection_alpha tests.concurrency.test_independent_correction_bound tests.integration.test_strict_protection_compositing -v
python -m unittest discover -s tests -t . -v
python scripts/development/run_native_tests.py
```

原生预加载入口要求 strict 栅格能力可用，避免将原生路径缺失时的 skip 当成原生验证成功。

修正配置已用相同 607 个质量输入、四种方法完成复验，结果单独保存在 `comparison_v2/`，不覆盖首轮。质量结果见下节；专门的 1080p 单/双线完整延迟主测与反向复验已在文末独立记录，不能拿混合尺寸效果回放代替。

| 检查 | 解释 |
|---|---|
| 几何外额外保护 | 分别计算相对算法自身几何和相对输入投影的 alpha 支撑。strict 自身几何外为零是定义检查；相对输入投影可因有限位置修正非零。 |
| 实拍七图 | 没有白漆/草地像素真值；几何外保护只是代理，不能称为绿色像素准确率或真实侵漆率。 |
| 照片派生连续帧 | 用已知运动对齐检查 alpha、广告残差和几何变化；它们不是实际连续直播录制。 |
| 合成真值 | 同时检查广告侵入白漆、真实条带外保护和缺漆处草地保留，防止以牺牲白漆保护换取“更窄”。 |
| 时序稳定 | 对齐后的 alpha 变化、广告残差、有效广告 alpha 和几何偏移分开报告，不以单个均值代表视觉无抖动。 |
| 耗时 | 同步调用包含本次等待及返回；生成输入、外部投影、合成、评分和写盘在外。混合尺寸效果回放不替代专门的 1080p 单/双线正式延迟基准。 |

不改变阈值来构造最终保护，不把评测真值传入算法，不删除首帧、切镜或慢帧。较窄的 strict 范围可能减少线外草地保留，也可能增加真实漆边被广告侵入；验收时必须同时查看二者及原图细节。默认内部完整保留的选择不以向内过渡换取更小的几何外代理。

## 首轮结果及修正依据

首轮 [完整报告](../outputs/strict_band_release/comparison/report.json) 和 [离线汇总](../outputs/strict_band_release/quality_summary_v1.json) 保留全部 607 个输入、四种方法的数字结果；首轮视觉产物继续留在本地，不覆盖。报告中的 `current` 是检查点 `35d0c8b` 的首轮 2px/一倍线宽方案，不是修正后的当前配置。

在其中的 60 帧 `synthetic_projection_jitter` 合成场景，结果为：

| 指标 | expanded 基线 | 首轮 strict + 全范围压缩 | strict + 旧独立修正消融 |
|---|---:|---:|---:|
| 相对合成真值的法向端点平均误差，px | 0.12546 | 0.55141 | 0.12546 |
| 合成白漆广告侵入比例 | 0.1464% | 21.5043% | 8.9247% |
| 对齐后 alpha L1 / union mass，逐帧比值算术均值 | 0.09679 | 0.36499 | 0.25707 |

数据来自该场景的 [逐项汇总](../outputs/strict_band_release/comparison/synthetic_projection_jitter/report.json)。侵入比例按该合成协议的白漆与广告权重计算，不是对实拍白漆的准确率。该场景显示：全范围压缩把高置信且准确的观察强拉回存在抖动的输入投影，不能把“修正更小”当成“更准确”。因此首轮 2px/一倍线宽方案不推荐作为默认，改为保留小修正幅度、只压缩较大异常。

旧独立修正消融保持了基线的位置误差，但硬几何条带下的侵漆和相对 mask 变化仍增加，说明去除外扩/羽化本身也有代价。修正独立位置限制不保证 strict 全面改善；必须在复验中继续报告这些退化，不能只公布几何外保护归零；下节继续列出这些退化。

## v2 最终质量复验

复验使用源码检查点 `988c849`，比较基线、当前 hard strict、`.5px` 向内过渡和旧独立修正四种方法。共 **607 个输入、2428 次正式同步调用**：七张静态实拍 ROI、各 60 帧共 420 帧照片派生序列，以及三个各 60 帧共 180 帧 1080p 合成场景。处理模式为 independent，四个外部调用线程，父/子段端点与宽度均由外部提供；这里没有相机估计或真实生产 GPU 广告合成。

证据：[v2 全部查看页](../outputs/strict_band_release/comparison_v2/index.html)、[完整逐帧索引与报告](../outputs/strict_band_release/comparison_v2/report.json)、[离线分组及逐样本汇总](../outputs/strict_band_release/quality_summary_v2.json)。新旧两轮的 607 个输入身份一致，基线和 `strict_unbounded` 输出逐帧保持一致；运行起止 221 个执行来源及两侧原生文件哈希一致。三个 strict 方法在有效评测域内，自身几何外非零 alpha 像素数均为零。这是几何支撑检查通过，不是白漆分割准确率证明。

普通和原生预加载全套各 **645 项测试通过**，分别为 [78.029s 普通测试记录](../outputs/strict_band_release/python_tests_v2.txt) 和 [79.112s 原生测试记录](../outputs/strict_band_release/native_tests_v2.txt)。[发布完整性核对](../outputs/strict_band_release/publication_checks.json) 确认此前 4578 个已发布结果文件保持原字节，冻结源码、数据、配置和夹具未修改。

### 七张困难原图

下表统计输入投影条带之外的保护 alpha 总和，单位为加权像素。没有人工白漆/草地像素真值，因此只用来检查额外保护范围，不用于判断实拍侵漆率或绿色识别准确率。

| 原图前缀 | expanded 基线 | v2 hard strict |
|---|---:|---:|
| `18075025` | 799.93 | 64.00 |
| `2222222` | 968.52 | 0.00 |
| `5D0AE877` | 747.88 | 40.00 |
| `7AD8ACED` | 1567.41 | 38.00 |
| `8AA7717B` | 845.64 | 15.00 |
| `A5F334C2` | 1106.32 | 62.00 |
| `A950DEF4` | 864.65 | 10.00 |
| 每图平均 | 985.76 | 32.71 |

七图合计，投影范围外 alpha 占总保护质量的比例由 **27.3711%** 降至 **1.2510%**。输入投影外不要求为零，因为位置校正可以移动整条有限条带；最终几何外为零。图像中的破损草皮、弱漆、泥土和模糊区域仍需查看原图与合成细节，不能根据这个代理认定检测都更准确。

### 420 帧照片派生序列

以下均在已知运动对齐后统计，排除首帧/切镜形成的不可比较对，共 406 个可比较帧对。几何变化是相邻结果的变化，没有独立位置真值；照片派生运动不是实际连续直播。

| 指标 | expanded 基线 | v2 hard strict |
|---|---:|---:|
| 法向端点变化平均 / P95，px | 0.71049 / 2.95598 | 0.78547 / 2.48758 |
| 方向变化平均，度 | 0.04144 | 0.02202 |
| 本帧观察使用状态切换次数 | 46 | 16 |
| alpha 变化质量总和，加权像素 | 204225.41 | 237705.88 |
| alpha L1 / union mass，合并帧对加权比例 | 0.15231 | 0.23213 |
| 广告颜色残差 MAE，逐帧平均 / P95 | 0.004588 / 0.011428 | 0.004940 / 0.009046 |
| 有效广告 alpha MAE，逐帧平均 | 0.007597 | 0.008764 |

方向变化、法向变化尾部和观察开关次数减少，但法向变化平均值、mask 绝对变化及相对变化、合成残差平均值均增加。七个派生序列各自的加权 alpha 相对变化都高于 expanded 基线。硬边界更窄、更陡，位置发生亚像素变化也可能让一整排像素切换，不能把“有限修正”解释成“视觉抖动已经全面改善”。合成 MAE 保留逐帧评测域加权结果的算术平均；没有用未记录的像素分母伪造跨帧像素加权总体 MAE。

### 180 帧合成真值及侵漆代价

合成集具有独立白漆、真实条带和缺漆区域真值。侵漆比例按所有帧的白漆/广告加权质量合并计算；缺漆保留比例在本次恒定广告 alpha 0.85、有效域全一的协议下计算。几何误差覆盖实际可比较的 537 个线帧，时序 alpha 共有 176 个可比较帧对。

| 指标 | expanded 基线 | v2 hard strict | v2 向内 `.5px` | strict + 旧独立修正 |
|---|---:|---:|---:|---:|
| 法向端点真值误差平均，px | 0.12697 | 0.13304 | 0.13304 | 0.12697 |
| 白漆广告侵入比例 | 0.1100% | 8.8224% | 19.0833% | 8.6510% |
| 真实条带外保护质量，每帧平均加权像素 | 1024.21 | 6.01 | 4.22 | 3.28 |
| 缺漆区域保留比例 | 100.0000% | 98.9122% | 85.7566% | 99.0780% |
| alpha L1 / union mass，合并帧对加权比例 | 0.08971 | 0.24200 | 0.23894 | 0.24096 |

hard strict 大幅减少真实条带外的额外保护，但侵漆从 **0.1100% 增至 8.8224%**；相对 alpha 变化也增加。向内过渡略微降低相对变化，却把侵漆进一步提高到 **19.0833%**，因此不选作默认。缺漆处 hard strict 仍保留约 98.9% 的原草地，没有修复缺漆或消除草地槽。

各合成场景的关键代价如下，避免只公布合并值：

| 场景，每个 60 帧 | 法向端点真值误差，基线 → v2，px | 白漆侵入，基线 → v2 |
|---|---:|---:|
| `parent_rescue` | 0.12576 → 0.12576 | 0.0000% → 8.0859% |
| `projection_jitter` | 0.12546 → 0.12546 | 0.1464% → 8.9247% |
| `zoom_cut_occlusion` | 0.12974 → 0.14816 | 0.1808% → 9.4342% |

v2 消除了首轮在 `projection_jitter` 中明显的欠修正，位置误差恢复到基线水平；切镜/遮挡场景仍有位置误差增加。strict 硬范围满足“条带内全保留、范围外为零”的明确几何要求，但它放弃旧边距对误差和栅格边缘的覆盖，不能同时宣称侵漆和视觉稳定性优于旧版。若业务优先确保真实漆边不被广告覆盖，应使用保留的 expanded 兼容配置作对照，由实际镜头、宽度标定及合成细节决定取舍。

## 专用模块耗时

数据来自 [完整配对审计](../outputs/strict_band_release/runtime_audit.json)，状态为 `verified`；本轮视觉、质量和耗时的统一入口为 [strict_band_release/index.html](../outputs/strict_band_release/index.html)。检查点 `988c849` 与基线 `d39e108` 对照，使用 i9-14900KF、1080p `zoom_cut_occlusion` 已知标定合成输入、4 个帧进程、每帧 3 个观察进程、auto 分组、minimal 诊断与各自原生库。外部相机估计不在计时中，模块内部投影/ROI、输入复制、IPC、资源等待、计算及结果返回均保留；启动、输入生成、广告合成和写盘在外。

主测每视野 600 帧，先基线单/双线，再当前双/单线；预先固定的反向复验每视野 240 帧，先当前单/双线，再基线双/单线。两轮只在各自内部同输入比较，不合并，也不拿较好的复验替换主测。240 帧走完整归一化轨迹，不是 600 帧的子集。

“独占”是外部一次只调用一帧，内部仍走同样的进程与 IPC；“四调用”是四个外部线程各自同步等待本帧。两者均为 independent，不是 ordered 排序等待计时。单位 ms；慢帧为完整调用 `>=10ms`，最长慢帧串按源顺序统计。

### 主测：每视野 600 帧

| 视野 | 版本 | 调用 | 平均 | P95 | P99 | 最大 | ≥10ms | 最长慢帧串 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 单线 | 基线 | 独占 | 7.068 | 12.383 | 15.194 | 18.158 | 105/600 | 2 |
| 单线 | 基线 | 四调用 | 7.455 | 9.682 | 10.875 | 11.753 | 17/600 | 2 |
| 单线 | v2 strict | 独占 | 7.087 | 12.390 | 15.620 | 25.807 | 80/600 | 4 |
| 单线 | v2 strict | 四调用 | 7.553 | 9.803 | 11.318 | 12.965 | 20/600 | 4 |
| 双线 | 基线 | 独占 | 9.854 | 17.429 | 19.943 | 25.210 | 152/600 | 3 |
| 双线 | 基线 | 四调用 | 10.353 | 12.985 | 14.221 | 16.416 | 335/600 | 15 |
| 双线 | v2 strict | 独占 | 9.842 | 16.516 | 19.438 | 28.905 | 148/600 | 7 |
| 双线 | v2 strict | 四调用 | 10.205 | 12.562 | 13.751 | 14.632 | 279/600 | 11 |

### 反向复验：每视野 240 帧

| 视野 | 版本 | 调用 | 平均 | P95 | P99 | 最大 | ≥10ms | 最长慢帧串 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 单线 | 基线 | 独占 | 7.264 | 12.883 | 14.581 | 17.876 | 50/240 | 2 |
| 单线 | 基线 | 四调用 | 7.827 | 9.802 | 10.850 | 11.423 | 9/240 | 1 |
| 单线 | v2 strict | 独占 | 7.185 | 12.434 | 14.830 | 15.965 | 45/240 | 1 |
| 单线 | v2 strict | 四调用 | 7.442 | 9.558 | 10.276 | 11.032 | 5/240 | 1 |
| 双线 | 基线 | 独占 | 10.065 | 17.110 | 19.300 | 27.545 | 63/240 | 3 |
| 双线 | 基线 | 四调用 | 10.458 | 13.418 | 14.826 | 16.002 | 125/240 | 23 |
| 双线 | v2 strict | 独占 | 10.381 | 17.987 | 19.671 | 21.593 | 69/240 | 3 |
| 双线 | v2 strict | 四调用 | 10.931 | 13.685 | 14.847 | 16.155 | 164/240 | 22 |

当前单线四调用主测平均 **7.553ms**、P95 **9.803ms**，仍有 **20/600** 次达到或超过 10ms；反向复验平均 **7.442ms**、P95 **9.558ms**，仍有 **5/240** 次慢帧。双线主测平均 **10.205ms**、P95 **12.562ms**，慢帧 **279/600**；反向复验平均 **10.931ms**、P95 **13.685ms**，慢帧 **164/240**。**本轮未达到双线 <10ms 目标，也不保证单线每帧 <10ms。**

单线四调用主测比基线略慢、反向复验更快；双线主测更快、反向复验更慢。尾部和慢帧比例也有混合变化，不能据此宣称策略带来可持续加速。独占的 P95/P99 和最大值按原记录保留，未因比并发慢而剔除；本次没有记录足够系统证据将这些波动归因到某一后台负载或 GC。

两轮共 1680 个配对输入、6720 次正式同步调用，全部输入、线宽 profile 及检测工作量配对一致；每个版本内部独占/四调用的输出逐帧位级一致，零失败、零丢帧。不同保护策略之间的 alpha/几何允许变化，未要求它们互相相等。

### 当前四调用主测的阶段耗时

下表为当前版本主测，列出平均 / P95，单位 ms。worker 流程及其子阶段是嵌套计时，不能把表中各行相加；并行观察任务的耗时总和也不能当成墙钟延迟。

| 阶段 | 单线：平均 / P95 | 双线：平均 / P95 |
|---|---:|---:|
| 输入复制 | 1.538 / 2.897 | 1.569 / 3.015 |
| 帧资源等待 | 0.174 / 0.814 | 0.187 / 1.188 |
| worker 排队/消息延迟 | 0.269 / 0.606 | 0.290 / 0.695 |
| worker 流程总计 | 5.094 / 6.188 | 7.612 / 8.962 |
| 其中：投影与 ROI | 0.614 / 1.126 | 0.678 / 1.239 |
| 其中：分块观察 | 3.915 / 4.960 | 5.993 / 7.035 |
| 其中：位置修正 | 0.120 / 0.141 | 0.270 / 0.311 |
| 其中：两张 alpha 栅格 | 0.202 / 0.237 | 0.331 / 0.387 |
| 返回消息延迟 | 0.271 / 0.542 | 0.294 / 0.565 |
| 调用方结果复制 | 0.068 / 0.222 | 0.101 / 0.293 |

双线当前主流程仍以分块观察为主，四调用的输入复制及进程往返也占据完整延迟；帧资源等待不是全部额外成本。上述等待全部包含在完整调用表中，没有为满足 10ms 而扣除。完整计数、启动/内存记录和每帧分项见审计引用的原始报告。
