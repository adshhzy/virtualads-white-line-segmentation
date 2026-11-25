# 固定场次线宽、整条物理线观测与有限子段保护

本轮在独立入口 `FullLineSegmenter` 实现预热测宽、整条投影线分块 STD-LSD、稳健加权 SVD、运动补偿后的位姿跟踪和有限子段 `protection_alpha`。现有 `ProtectedWhiteLineSegmenter` 与 `CalibratedWhiteLineSegmenter` 未改动；修改前的 `protection-alpha-v1`（143c515）另按原始字节冻结为 `white_line/baselines/protection_v1/`，19 个来源文件的 SHA256 见该包 `SNAPSHOT.json`。

最终实测证明全线外部证据能明显改善“目标子段破损 + 投影误差”的合成场景，但尚不能称为所有场况下更稳定的替代品：七图派生位置变化仍大于旧版，真实片段没有物理线宽估计成功的证据；1080p 三目标 CPU 核心 P95 为 32.81–35.65 ms，尚未满足完整 30 fps 直播链路预算。以下保留实际收益和失败边界，新入口不自动替换旧业务调用。

## 数据与几何约定

业务保护 `center_midline`、`left_penalty_front`、`right_penalty_front` 三个有限子段。观测父线分别是整条中线、左禁区前沿直线、右禁区前沿直线。子段须与对应父线共线且位于父段内。每帧可提供全部三组几何，由模块投影并计算哪些子段进入画面。父线部分入画时只用画内证据。子段离屏时没有子段 alpha，独立模式跳过其父线定位，有序模式可继续利用画内父线更新跟踪状态。

内置模板使用 105 × 68 坐标系。上游每场拟合后，把观察父线 `parent_segments_world` 和保护子段 `segments_world` 一次传给 `FullLineSegmenter`，预热和直播共用这套坐标。两组端点均按中线、左禁区前沿、右禁区前沿排列，形状为 `(3, 2, 2)` 或 `z=0` 的 `(3, 2, 3)`。构造时省略一组会使用该组的内置坐标，仍检查父子段共线及包含关系。拟合使直线位置发生变化时应一并提供两组新坐标。

`observe_warmup()` 和 `process()` 也支持单次调用覆盖，未传的字段沿用实例配置。有序模式发现世界坐标模板改变时会重新开始位置跟踪。场次改变时创建新实例，装载或重新冻结该场的物理线宽。由外部直接提供全图像素端点及宽度时，使用 `process_projected()`。该入口依据本帧 `priors` 与 `parent_priors` 确定区域。

标定输入可以是平面单应矩阵 `world_to_image`，或同一坐标系下的 `K`、`w2c`。后者保留相机深度检查。图像与标定必须已经处理镜头畸变；当前模型不会把畸变曲线拟合成真实直线。

`coordinate_units="metres"` 是调用方对坐标单位的声明。任意归一化球场单应矩阵不能自动变成实测米制标定。TS-WorldCup 对照明确使用 `normalized_pitch_chart`，其 profile 的 `widths_m` 为 `null`，不作为物理宽度真值。

## 预热与冻结

预热对父线运行与直播相同的分块观察器。只有可靠双边配对才提供测宽，单边推断不能参与宽度学习。双边样本保存中心、沿实际局部边方向计算的垂直宽度及其全图法向；以中心 ± 半宽 × 法向得到两个像素点，逆投影到地面后取物理线法向上的距离。

首先在一帧内稳健汇总，再对多个独立帧汇总，避免把同一帧的几百个采样点当成几百次独立测量。默认每条线至少 3 个有效预热帧；用于测宽的图像宽度至少 2.5 px。单帧及跨帧的相对 MAD 均受门限限制。4–18 cm 的默认有效范围是工程异常检查，不是比赛规则的声明。应优先从较近、较清晰、标定可靠的镜头预热。

`freeze_widths()` 在任何目标证据不足时失败，不会悄悄使用默认测量。如果业务明确选择名义宽度，可以传入 `fallback_widths`；profile 会逐条记录 `estimated` 或 `explicit_fallback`、有效帧数、离散度与原因。冻结后不能再吸收图像测宽；切镜头和 `reset_tracking()` 不会重置场次宽度。换场次应新建实例或装载新场次 profile。

预热与直播各自检查帧序；预热中即使没有有效宽度的帧也不能重复提交。无效输入不会推进状态。profile 可序列化为 JSON，同场次多机位可共享物理宽度，但每个有序镜头流需要独立位置跟踪实例。

## 直播位置与方向

每帧只对整条投影父线附近的条形小块运行 LSD，不在全图搜索所有白线。默认沿线块长 160 px、重叠 24 px、法向搜索半径 16 px。各块独立做亮度归一化；原图亮度、边缘极性、夹层中心亮度、角度、长度、遮挡等检查约束候选。局部归一化服务于边缘观察，不再逐像素裁掉最终保护条带。

可靠双边先形成中心线采样；在未被双边覆盖的沿线采样区间，仅在严格位置约束下补充低权重单边修正，不因少量双边出现而丢掉整个块的其余单边证据。采样点统一回到全图坐标，沿线去重，并限制每块总权重。局部块与全局样本的 SVD 候选经过全局一致性选择，再做 Huber IRLS 加权 SVD，降低一小块浅色泥土、圆弧或错误亮边的高杠杆影响。门限基于可见父线锚点，离屏远端的外推误差不会直接误拒可见证据。

上一帧父线先由背景运动映射到当前帧，再在当前投影线的可见锚点处融合两个法向偏移，联合稳定位置与方向。默认可靠观察的时间常数为 100 ms。短时缺观测时，若存在可靠观测建立的历史、有效运动且门控通过，保留预测位置，最长 `observation_hold_ms=250` ms；超过期限才以 200 ms 时间常数逐渐回到当前标定。缺少可靠历史不能假装进入保持状态；运动/几何门控失败也会清除保持资格。可传入独立 `motion_h`，否则沿用已验证的缩略图 LK/RANSAC 估计器；图像运动失败时可退回相邻标定变换。切镜头、分辨率/模板变化和大时间间隔清除位姿历史。

修正以同一刚性变换作用于有限业务子段；修正超出搜索半径时减小旋转角和位移，保持子段长度。子段最终两端宽度严格等于当前相机对已冻结世界线宽的投影宽度，不吸收 LSD 测宽，也不对像素宽度做滞后 EMA。

这并不保证完全无抖动：标定尺度本身抖动会直接进入投影宽度，错误运动或错误边缘也会影响位置。上游应稳定相机尺度并明确切镜头；若整条父线都没有可信证据，当前输出依赖标定及短时保持后逐渐衰减的历史修正，不能声称恢复了真实位置。切镜头后的首次捕获也没有先前可靠历史可用。

## 保护与广告接入

`result.regions` 中的 `protection_alpha` 是 ROI 局部 float32、范围 [0,1]；1 表示保留原视频。输出长度仅覆盖规定子段，观察到的父线其余部分不加入保护。投影宽度以外的默认安全边距 0.75 px、羽化 1 px、端点余量 1 px 单独配置，不写回物理宽度。

此入口不计算 `visible_mask`，该字段为 `None` 并附明确诊断。原像素可见性接口和冻结基线继续可用，但可见性不能再乘回保护 alpha 而重新制造断裂。原有 `render_with_protection` 可直接接收新结果的 regions；现有前景遮挡与保护取 max，并关闭重复羽化。

缺漆区域保留下来的仍是原草地，不会被涂成白色。因此连续条带会产生草地槽；固定正确宽度、有限子段和小安全边距只能限制其范围，不能同时保证缺漆处广告连续和条带完整保护。报告分别量化白漆侵入、缺漆区域保留以及线外额外保护，避免用“没有断裂”掩盖草地槽成本。

```python
import json
from white_line.full_line import FullLineSegmenter
from white_line.protection_compositing import render_with_protection

segmenter = FullLineSegmenter(
    match_id="match-2026-10-27", coordinate_units="metres",
    parent_segments_world=parent_segments, segments_world=target_segments,
)
for frame in warmup_frames:  # 本业务提供的有序、已标定预热帧
    segmenter.observe_warmup(
        frame.bgr, frame.id, frame.timestamp_ms,
        K=frame.K, w2c=frame.w2c, scene_id=frame.shot_id,
        occlusion_mask=frame.foreground_mask,
    )
profile = segmenter.freeze_widths()  # 不足则继续采集；不要冒充估计成功
with open("match_widths.json", "w", encoding="utf-8") as stream:
    json.dump(profile, stream, ensure_ascii=False, indent=2)

for frame in live_frames:
    result = segmenter.process(
        frame.bgr, frame.id, frame.timestamp_ms,
        K=frame.K, w2c=frame.w2c, scene_id=frame.shot_id,
        occlusion_mask=frame.foreground_mask, force_cut=frame.is_cut,
    )
    output = render_with_protection(
        renderer, frame.ad_data, frame.bgr, ad_materials, result.regions,
        foreground_items=frame.foreground_items,
    )
```

`renderer` 应通过既有 `make_protection_renderer` 初始化；示例中的视频源、相机标定、前景模型和广告业务数据由真实系统提供。已有宽度档案时在构造器中加 `width_profile=profile`，同时传入当前场次的两组端点，直接处理直播帧。

## 对照设计与复现

三方法独立实例、独立计时，直播调用顺序轮换：冻结 `protection_v1`、`full_parent`、同宽度 profile 的 `child_only`。预热及 profile 冻结单独记录，读图、生成数据、指标计算、CPU 参考合成和写视频不计入核心处理耗时。全线方法没有计算旧版可见 mask，所以其耗时收益也包含省去该分支，不能全部归因于分块 LSD。

七张原图只有截取 ROI，没有全图父线上下文和物理相机标定。这组的父段等于子段，使用原始像素宽度先验；派生帧只按已知图像运动运输宽度，不加入人为逐帧测宽抖动。不能把这组结果称为“已验证全线预热测宽”。合成数据才提供独立物理/像素真值；真值不传入算法。真实 TS 片段中，每种方法独立估计图像运动，公布标定仅用作事后对齐参考，不是独立运动真值。

```text
python -m unittest discover -s tests -t . -q
python scripts/evaluation/run_full_line_compare.py --output outputs/full_line_trial
python scripts/audits/audit_full_line_artifacts.py outputs/full_line_trial/seven_static
```

默认包括七图静态、每图 18 预热 + 30 直播派生帧、两个各 10 预热 + 30 直播的 TS 片段、三个各 18 预热 + 30 直播的 1080p 合成场景。已有非空输出目录会被拒绝，避免覆盖历史证据。真实帧须先按 [已标定 ROI 说明](CALIBRATED_ROI_PIPELINE.md) 下载。

完整逐帧数值、输入哈希和几何记录保留；全尺寸像素数组仅稀疏保留首帧、周期帧、末帧、切镜头和最差侵入帧。审计对这些缓存重新计算合成与像素指标，对所有帧检查几何、投影宽度不变量和汇总；不将稀疏像素审计表述为逐帧像素重算。公开广播媒体只留在本地缓存，仓库仅发布其数字摘要和来源信息。

## 2026-10-27 最终结果

[精选报告入口](../outputs/full_line_hold_release/published/index.html)提供七图、局部对比、连续回放、合成真值评估与六组数字摘要。共 567 帧，其中 200 帧预热、367 帧直播评分；零处理失败、零缺失目标输出。322 项单元测试通过，wheel 从仓库外导入并核验全部 19 个冻结文件与嵌套清单。六组产物审计通过，对稀疏缓存精确重算，对全部帧验证新输出宽度与相机投影一致。

下表是 CPU OpenCV 单线程的完整 `process` 调用，单位 ms；数字为平均 / P95。前两行是原尺寸 ROI，TS 是原生 720p，后三行才是 1080p 三目标。新入口省去了旧版 visible-mask 分支，代价与观测范围均不同。

| 数据 | 冻结旧版 | 全线新版 | 仅子段消融 |
|---|---:|---:|---:|
| 七张静态 ROI | 14.43 / 19.63 | 7.72 / 10.73 | 7.07 / 9.85 |
| 七图派生连续帧 | 12.70 / 19.15 | 6.93 / 9.97 | 6.82 / 9.97 |
| TS 真实片段 | 17.47 / 20.21 | 16.24 / 18.83 | 12.65 / 15.31 |
| 1080p 破损、准确投影 | 32.67 / 34.04 | 32.08 / 32.81 | 20.13 / 21.57 |
| 1080p 破损、投影抖动 | 32.85 / 34.39 | 32.06 / 33.68 | 20.49 / 21.71 |
| 1080p 缩放、切镜与遮挡 | 32.44 / 34.15 | 33.15 / 35.65 | 20.33 / 22.68 |

合成白漆侵入率按可见白漆与广告不透明度加权，表示仍穿过保护的广告份额，不是白漆分类准确率。位置误差是有限子段两端的法向 MAE。

| 场景 | 旧版 / 全线 / 仅子段侵入率 | 旧版 / 全线 / 仅子段位置误差 px |
|---|---:|---:|
| 破损、准确投影 | 0% / 0% / 0% | 0.0002 / 0.1266 / 0.0092 |
| 破损、投影抖动 | 13.608% / 0.133% / 10.691% | 1.615 / 0.125 / 1.506 |
| 缩放、切镜与遮挡 | 18.712% / 0.153% / 19.727% | 1.758 / 0.197 / 1.867 |

在投影抖动场景，运动对齐后位置变化由旧版 0.1321 px 降为 0.0045 px；缩放场景由 0.1383 降为 0.0233 px。目标子段缺乏证据时，父线其他清晰部分确实提供了纠偏信息。但在准确标定场景，全线反而增加约 0.127 px 测量误差，不能声称所有时候都应强行修正准确投影。

草地槽没有被掩盖：全线方法在三组合成中都保留了 100% 的缺漆目标区域。预期线条范围之外的额外保护折合像素/帧，准确投影场景由 1037 增至 1079；投影抖动场景由 1488 降至 1081；缩放场景由 1397 降至 958。改善定位能减少偏在白线外面的槽，但正确条带内部的真缺漆仍会显露原草地。

七图派生序列的对齐 alpha 变化指标从第一轮 0.03642 降至最终 0.03005，仍高于旧版 0.02602；法向位置变化从第一轮 0.11796 降至 0.07756 px，仍高于旧版 0.03329 px。清晰六图均比第一轮改善，完全无可靠观察的模糊图保持不变。剩余差距包含切镜头首次失检后的重新捕获，不能靠保留上一个镜头的历史来掩盖。七图中全线与仅子段输出相同，符合其缺少外部上下文的事实。

TS 的归一化 alpha 变化为旧版 0.13017、新版 0.16734；但法向位置变化仅为 0.3082 与 0.3099 px，支持区绝对 alpha L1 变化约由 143.53 降至 139.78，归一化分母约由 1026 降至 771。因此不能把该比值的上升直接解释成位置变得更抖。两段真实片段的六个宽度记录全部为显式名义回退，零有效预热测宽帧；它们既无独立像素真值，也没有真实前景分割输入，演示中的广告会覆盖部分球员。合成的遮挡输入用于单独验证前景 max-union，不冒充真实球员检测。

三组合成的九个宽度记录均来自预热估计，无名义回退。第一轮与最终轮的 567 个输入像素 SHA 完全一致；第一轮执行源已在本地 `outputs/full_line_release/source_snapshot` 保留并通过历史审计。审计的 `--source-root` 可显式指定执行源树，必须逐文件匹配报告哈希，不允许混拼当前和历史源码。

## 实际 GPU 合成验证

使用最终投影抖动序列的第 33 帧、同一原图、同一广告素材及三份真实 alpha，经 `virtualads.ImageRenderer.render_img` 在 RTX 4090 上检查。三法 alpha max-union 完全一致，alpha=1 的像素与原图完全一致，alpha=0 的像素与无保护广告结果完全一致；分数 alpha 相对经过 uint8 量化的参考最多差 1 色阶。[GPU 检查记录](../outputs/full_line_hold_release/gpu_renderer/gpu_check.json)与[实际合成局部](../outputs/full_line_hold_release/gpu_renderer/comparison.jpg)均已保存。

每法预热 6 次、测量 30 次，轮换顺序；全线新版合成调用平均 12.93 ms、P95 13.70 ms，旧版 12.90 / 13.84 ms。该测量上传一张已保存的全帧 alpha，返回已同步且独立的 NumPy 图像，使用合成 fixture 的 identity blur 回调；它不包含 CPU 线检测，也不是生产中的三个局部 ROI 上传、真实相机运动模糊或视频编解码链路。不得把两个独立实验的平均耗时相加后声称测得端到端延迟。

```text
python scripts/integration/check_full_line_renderer.py --prepare-checkpoint outputs/full_line_trial/synthetic_projection_jitter/frames/00033 --output outputs/full_line_trial/gpu_renderer/gpu_input.npz
# 在安装了 virtualads / CUDA 的环境中运行；尊重 PASTE_GPU_PYTHON
python scripts/integration/check_full_line_renderer.py --input-npz outputs/full_line_trial/gpu_renderer/gpu_input.npz --output outputs/full_line_trial/gpu_renderer/gpu_check.json --repeats 30 --warmup 6
```
