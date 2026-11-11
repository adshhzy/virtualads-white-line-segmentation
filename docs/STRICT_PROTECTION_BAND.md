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

修正配置将用相同 607 个质量输入、四种方法复验，输出到新的 `comparison_v2/`，不覆盖首轮。修正配置的正式效果与耗时结果待同输入运行、逐帧核验后补充，不提前宣称改进幅度。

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

首轮 [完整报告](../outputs/strict_band_release/comparison/report.json) 和 [查看页](../outputs/strict_band_release/comparison/index.html) 保留全部 607 个输入、四种方法的结果。报告中的 `current` 是检查点 `35d0c8b` 的首轮 2px/一倍线宽方案，不是修正后的当前配置。

在其中的 60 帧 `synthetic_projection_jitter` 合成场景，结果为：

| 指标 | expanded 基线 | 首轮 strict + 全范围压缩 | strict + 旧独立修正消融 |
|---|---:|---:|---:|
| 相对合成真值的法向端点平均误差，px | 0.12546 | 0.55141 | 0.12546 |
| 合成白漆广告侵入比例 | 0.1464% | 21.5043% | 8.9247% |
| 对齐后 alpha L1 / union mass，均值 | 0.09679 | 0.36499 | 0.25707 |

数据来自该场景的 [逐项汇总](../outputs/strict_band_release/comparison/synthetic_projection_jitter/report.json)。侵入比例按该合成协议的白漆与广告权重计算，不是对实拍白漆的准确率。该场景显示：全范围压缩把高置信且准确的观察强拉回存在抖动的输入投影，不能把“修正更小”当成“更准确”。因此首轮 2px/一倍线宽方案不推荐作为默认，改为保留小修正幅度、只压缩较大异常。

旧独立修正消融保持了基线的位置误差，但硬几何条带下的侵漆和相对 mask 变化仍增加，说明去除外扩/羽化本身也有代价。修正独立位置限制不保证 strict 全面改善；必须在复验中继续报告这些退化，不能只公布几何外保护归零。
