# 已标定全图到三个指定白线段

本次实现按实际业务入口工作：每帧输入完整图像和已有标定，投影三个固定语义线段，截取带上下文的 ROI，在 ROI 内判断可见白线像素，再按需回填整帧。临时前置系统读取公开数据提供的单应矩阵，不训练或冒充一个新的相机标定器。

`white_line.calibrated_pipeline.CalibratedWhiteLineSegmenter` 是该流程的新入口。原 `segment_utils.py`、`white_line.integration`、自动单目标 tracker 和所有冻结基线均保留。旧 `integration` 输出的是几何条带；调用新流程才会获得这里的逐像素 `visible_mask`。

## 三个区域的含义

| 固定 ID | 分割对象 |
|---|---|
| `center_midline` | 中圈内的中线段 |
| `left_penalty_front` | 左侧禁区弧所对应的禁区前沿直线段 |
| `right_penalty_front` | 右侧对应直线段 |

三个 ID 始终存在。目标出画时返回 `out_of_frame`，不将其余 ROI 重新编号，不用附近的另一条线替代。投影端点是有限业务范围；ROI 外扩提供草地背景，不改变应分割的线段长度。沿线端点容差默认 2 px；法向搜索区、几何软约束和窄 `geometry_band` 分开，最终可见像素不受窄条带硬裁剪。

```mermaid
flowchart LR
    A[完整视频帧] --> C[投影三个固定线段并裁取 ROI]
    B[每帧已有 K/w2c 或平面 H] --> C
    B --> D[共享前后帧平面运动]
    C --> E[有限线段局部法向修正与像素证据]
    E --> F[按区域 ID 对齐历史置信度并融合]
    D --> F
    F --> G[三个 ROI visible_mask]
    G --> H[可选整帧回填]
```

## 实现与状态

`projected_regions.py` 负责投影、画面裁切、物理线宽投影和端点范围。它保留浮点投影端点，bbox 使用整帧 `xyxy`、右下端不含。支持仅部分入画、完全出画、奇异矩阵和地平线穿越；K/w2c 入口额外拒绝相机背面目标。仅有 H 时不能凭其整体正负号判断相机前后。

`calibrated_pipeline.py` 每帧使用投影先验，不再运行 LSD 找出任意主线。它在可见业务线段上采样法向亮度剖面，修正少量位置和宽度误差；默认最多修正 16 px。短小的可见比例只估计平移和宽度比例，避免将局部角度噪声外推到很长的不可见线段。局部整体拟合失败时保留投影先验，仍进行像素证据计算，不再因为一项全局拟合质量而清空整段。

像素判定复用当前 `SoftVisibilityEstimator(background_mode="v3")`：局部背景、相对亮度、结构支持和几何软约束共同决定输出。时序融合复用当前 `fuse_confidence`，将前帧 ROI 原点、当前 ROI 原点和全图运动正确组合。有限目标范围在融合前作用于证据；当前暗处、未知背景及传入遮挡不因历史而被补成白线。置信度是启发式分数，不是语义概率或合成 alpha。

前后帧全图运动为 `H_current @ inv(H_previous)`，三个 ROI 共享一次计算。每个 ID 单独保存局部置信度、mask、弱证据年龄和几何残差；不为三个目标分别复制完整历史帧。ROI 大小和原点变化不会改变目标身份。切镜、场景 ID 变化、画面尺寸变化、球场模板变化、超过 250 ms 的间断会重置历史。调用方已知切镜时应传 `force_cut=True`，此入口不另做自动切镜识别。

`calibration_confidence` 默认 1。低于 `.65` 关闭历史对齐融合，只有 `0` 完全禁止可见输出；它不是经过校准的概率，低分不等于某个精度保证。公开数据未提供此质量值，回放采用默认值。严重标定错误仍可能指向错误线段，16 px 的局部修正不能取代可靠标定。

## 接入方式

```python
from white_line.calibrated_pipeline import CalibratedWhiteLineSegmenter

segmenter = CalibratedWhiteLineSegmenter()
for frame_id, timestamp_ms, frame_bgr, K, w2c, shot_id in calibrated_stream:
    result = segmenter.process(
        frame_bgr, frame_id, timestamp_ms,
        K=K, w2c=w2c, scene_id=shot_id,
        # occlusion_mask=full_frame_foreground_mask,
        # force_cut=shot_changed,
    )
    for region in result.regions:
        if region.bbox is None:
            continue
        x0, y0, x1, y1 = region.bbox
        roi_mask = region.visible_mask  # ROI 局部 uint8，0/255
        # 按 region.region_id 使用业务结果
    full_mask = result.compose_full_frame_mask()  # 可选，仅分配一张整帧 mask
```

也可用 `world_to_image=H` 替换 K/w2c。H 将球场平面坐标映射到当前输入全图像素；不能传反向的 image→world H。世界坐标以球场中心为原点、x 为长边、y 为短边、z=0，默认沿用原集成模块的三个业务线段。非默认球场模板通过 `segments_world` 同步传入三个目标端点，不能只改 H 而继续沿用不匹配的模板。默认物理漆宽 `.12 m` 是初值，可配置并会受当前观测修正。

图像应已完成所需的畸变校正；缩放或裁图后必须同步变换标定。`frame_id`、毫秒时间戳在同场景内严格递增。同一实例按顺序复用，不能并发调用。`geometry` 和 `projected_endpoints` 是整帧坐标，其余像素数组是 ROI 坐标。`visible` 状态只代表有输出，不能解释为输出完全正确。

## 公开数据与临时前置系统

查阅了 [SoccerNet 标定任务](https://www.soccer-net.org/tasks/camera-calibration)及其[官方评估说明](https://github.com/SoccerNet/sn-calibration#evaluation)。其场线标注不能直接当作真实相机参数。因此这次采用已有平面 H 的 WorldCup2014 和 TS-WorldCup，读取标注替代前置估计器。

| 数据 | 本次选取 | 原生尺寸 | 用途 |
|---|---|---|---|
| WorldCup2014 | 12 张独立全图，中/左/右各 4 张 | 1280×720 | 三种目标与投影误差检查 |
| TS-WorldCup | 左、右各 40 张真实连续帧，共 80 帧 | 1280×720 | 移动 ROI、球员运动、镜头变化 |
| TS-WorldCup 放大版 | 同 80 帧，缩放图像并同步变换 H | 1920×1080 | 分辨率成本检查，非原生 1080p 证据 |
| 本项目合成序列 | 24 帧，三目标同时入画 | 1920×1080 | 三 ROI、已知运动与显式遮挡接口验证 |

WorldCup2014 来自[原始公开归档](https://nhoma.github.io/data/soccer_data.tar.gz)，其原 H 是 image→115×74 yard 模板；[tvcalib 官方转换代码](https://github.com/MM4SPA/tvcalib/blob/main/scripts/write_per_sample_output_from_wc14_homography.py)提供了这一约定的依据。TS-WorldCup 来自 [KpSFR 数据说明](https://github.com/ericsujw/KpSFR/blob/main/dataset/DATASET.md)，模板采用其[代码定义](https://github.com/ericsujw/KpSFR/blob/main/utils.py)的 114.83×74.37 yard。

适配器将源模板中心平移并按两个轴归一化到 105×68，保存原 H 和完整转换矩阵，目标端点同步转换。这是模板归一化，不冒称精确的 yard→meter 等比换算。回归测试逐点检查新投影与原 H 的逆变换一致。源模板目标为中线中心上下各 10 yard、禁区前沿中心上下各 8 yard。

下载脚本固定 WorldCup2014 归档 SHA256；TS 使用有上限的 HTTP Range 按 ZIP 成员取图和 H，校验归档版本、成员 CRC 及缓存哈希，本次 TS 实际传输约 20.74 MB。源图、源 H 缓存放在 ignored `outputs/datasets/`。仓库保留 manifest、来源、哈希、代码、统计和合成展示，不将这批广播源图及其预览复制进 Git。

TS 未取得原始 fps 元数据，`replay_fps=25` 是明确记录的回放时间假设，不能称为已验证的真实 25 fps。静态 12 图每张独立 scene，其浏览视频不用于连续帧稳定性判断。公开数据提供近似几何标定，没有可见白线像素 GT；不报告 IoU、Dice 或准确率。

## 复现

在仓库根目录、已安装本项目的 Python 环境执行，输出指定新目录：

```text
python scripts/data/prepare_calibrated_samples.py
python scripts/evaluation/run_calibrated_demo.py --manifest data/calibrated_demo/wc14.json --output outputs/wc14_reproduced
python scripts/evaluation/run_calibrated_demo.py --manifest data/calibrated_demo/ts_worldcup.json --output outputs/ts_reproduced
python scripts/evaluation/run_calibrated_demo.py --manifest data/calibrated_demo/ts_worldcup.json --resize 1920 1080 --output outputs/ts1080_reproduced
python scripts/evaluation/run_calibrated_demo.py --synthetic --frames 24 --width 1920 --height 1080 --fps 30 --output outputs/calibrated_synthetic_reproduced
python scripts/audits/audit_calibrated_artifacts.py outputs/ts_reproduced
python scripts/diagnostics/diagnose_calibrated_temporal.py outputs/ts_reproduced
python -m unittest discover -s tests -t . -v
```

`prepare_calibrated_samples.py --dataset wc14` 可只取静态样本；`--dataset ts-worldcup --frames 40 --replay-fps 25` 取连续片段。manifest 格式为 `calibrated-roi-v1`，包含固定 ID、三个世界线段、逐帧图像/标定/scene/时间与来源哈希；新前置系统可直接生成同格式。CLI 的 `--no-baseline`、`--no-video` 可关闭对照或视频写出。

每组结果含完整输入、ROI 原图、`geometry_band`、`visible_mask`、16 位置信度、搜索区、目标端点范围、六栏对照、全图叠加与回填 mask、逐阶段耗时及 HTML/MP4。完整本地报告为 `outputs/calibrated_roi_isolated/{wc14,ts_worldcup,ts_worldcup_1080,synthetic}/index.html`。前三组媒体需在本地下载复现；[合成完整展示](../outputs/calibrated_roi_isolated/synthetic/index.html)随仓库保留。

## 实测与解释边界

以下在当前 Windows / Python 3.12 / CPU OpenCV 单线程环境，各序列单遍、源码固定、无并行测试干扰。包含首次初始化，排除读图、缩放、报告写出及前置标定估计。新流程计时包括共享投影/运动和本帧全部三个 ID，其中出画目标跳过像素计算。

| 组别 | 每帧有效 ROI | 新流程均值 / P95 / 最大值 ms | 冻结 v3 自动冷启动合计均值 ms |
|---|---:|---:|---:|
| WC14 12 图 | 1 | 9.71 / 11.24 / 11.66 | 14.18 |
| TS 80 帧原生 720p | 1 | 9.24 / 10.38 / 12.59 | 12.37 |
| TS 80 帧放大 1080p | 1 | 10.69 / 12.23 / 14.15 | 14.24 |
| 合成 24 帧原生 1080p | 3 | 25.86 / 27.29 / 29.86 | 39.76 |

可选整帧 mask 回填另计，四组均值约 0.16 / 0.16 / 0.18 / 0.22 ms。此短序列分割成本在 25/30 fps 的单帧预算内，但不能据此验收完整直播系统：前置标定、解码和调度成本另算，真实三 ROI 同时入画未在这两个公共短片段中得到覆盖。

冻结 v3 对照在相同裁图上每帧独立自动冷启动，不接收几何先验，也没有历史，构造器不计入 process 时间；这是原有裁图后自动检测用法的参考，不是公平的纯时序消融。不能将表中的差异全部归因于时序算法改进。`weak-line-v3` 标签及冻结文件不变。

连续帧诊断使用数据 H 对齐前后 mask，在共同可见的有限业务范围内统计 XOR/union；缺失输出单独计数，不当作零抖动。两方法共同可计的帧对如下：

| 组别 | 共同帧对 | v3 / 新流程平均 XOR÷union | 全部候选帧对中缺失：v3 / 新流程 |
|---|---:|---:|---:|
| TS 720p | 71 | .2832 / .2267 | 7 / 0（共 78） |
| TS 放大 1080p | 66 | .2531 / .2147 | 12 / 0（共 78） |

数值描述输出变化，不能单独证明质量或稳定性提升。真实遮挡、标定噪声、最近邻重采样及误分均会影响它；这里 v3 没有历史，双方先验条件不同。新方法 78 对全部计分时均值分别为 .2426、.2074，与表中的共同子集不能混用。

人工查看发现：WC14 样本 068 原标定与实际漆线有偏差，局部修正后目标范围内可见线恢复，但附近仍有零星草地误分；TS 右侧片段末帧的白衣球员被误分，端点附近也存在圆弧吸附。公开回放没有外部球员遮挡 mask，不能宣称已解决语义遮挡。合成遮挡使用已知遮挡 mask，仅验证接口和时序清除契约。下一步应补真人遮挡分割和实际 1080p 镜头/像素标注，而不能依靠填满几何条带掩盖这些问题。

## 验证证据

198 项测试通过，包括原始/冻结来源、坐标方向/尺度、相机背面、动态 ROI、有限业务端点、当前证据与遮挡、历史重置、返回数组独立、异常状态回滚和回放输出契约。见[测试日志](../outputs/calibrated_roi_tests.txt)。4 组共 196 帧、244 个有效 ROI 的裁图像素、全图回填、端点范围、源码 SHA、HTML 依赖和视频完整帧数全部通过审计。

| 组别 | 正式统计 | 逐阶段 CSV | 产物审计 | 时序诊断 |
|---|---|---|---|---|
| WC14 | [JSON](../outputs/calibrated_roi_isolated/wc14/report.json) | [CSV](../outputs/calibrated_roi_isolated/wc14/timings.csv) | [审计](../outputs/calibrated_roi_isolated/wc14/artifact_checks.json) | 独立照片不统计 |
| TS 720p | [JSON](../outputs/calibrated_roi_isolated/ts_worldcup/report.json) | [CSV](../outputs/calibrated_roi_isolated/ts_worldcup/timings.csv) | [审计](../outputs/calibrated_roi_isolated/ts_worldcup/artifact_checks.json) | [JSON](../outputs/calibrated_roi_isolated/ts_worldcup/temporal_diagnostics.json) |
| TS 放大 1080p | [JSON](../outputs/calibrated_roi_isolated/ts_worldcup_1080/report.json) | [CSV](../outputs/calibrated_roi_isolated/ts_worldcup_1080/timings.csv) | [审计](../outputs/calibrated_roi_isolated/ts_worldcup_1080/artifact_checks.json) | [JSON](../outputs/calibrated_roi_isolated/ts_worldcup_1080/temporal_diagnostics.json) |
| 合成三目标 | [JSON](../outputs/calibrated_roi_isolated/synthetic/report.json) | [CSV](../outputs/calibrated_roi_isolated/synthetic/timings.csv) | [审计](../outputs/calibrated_roi_isolated/synthetic/artifact_checks.json) | [JSON](../outputs/calibrated_roi_isolated/synthetic/temporal_diagnostics.json) |

JSON 中的媒体/缓存路径记录完整实验现场，克隆后不会自动拥有公开广播媒体。下载并回放可重新生成这些文件；仓库精选产物边界见 [repository_artifacts.json](repository_artifacts.json)。原七张 ROI 的 v3/v4 对照保留在 [CONTINUITY_V4.md](CONTINUITY_V4.md)，它们缺少对应全图和原标定，不能伪造为这次的全图投影实验。
