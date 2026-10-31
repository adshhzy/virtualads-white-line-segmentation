# 公开连续帧的补充留出验证

用户确认暂时没有本地近景与实测标定数据，因此本轮继续使用公开数据。算法、阈值和原 `refined-line-v2` 标签保持冻结，仅补充此前未使用的片段，分开验证预热测宽门控与位置跟踪。

数据来自 [KpSFR 官方 TS-WorldCup 项目](https://github.com/ericsujw/KpSFR)。其公开内容提供连续图像与球场平面单应标注；本项目使用的模板归一化为 105 × 68 坐标。归一化坐标、可见性投影和公开 H 都不构成独立的实测漆宽或像素分割真值。

## 固定选择与边界

[选择计划](../data/public_holdout_v1/selection_plan.json)在下载和分割前保存。排除原来使用过的来源组，在 2014/2018 × left/right 四格内按固定字典序选择未使用来源，不按分割表现换片段。每段固定取原始 IMG001–030：前 10 帧用于预热，后 20 帧用于直播处理。文件名不同不能单独证明比赛不同；片段身份按公开源标识记录。

| 来源年份及视角 | 固定片段 |
|---|---|
| 2014 左侧 | `left/2014_Match_Highlights2_clip_00006-1` |
| 2014 右侧 | `right/2014_Match_Highlights5_clip_00010-2` |
| 2018 左侧 | `left/2018_Match_Highlights2_clip_00015-1` |
| 2018 右侧 | `right/2018_Match_Highlights1_clip_00020-2` |

归档没有 center 类别；中线是否实际入画以公开 H 的交集检查另记，不为补覆盖临时改选。播放与时间滤波按 25 fps 假设运行，归档未提供本项目可核验的原始采集帧率。没有真实前景 mask，零遮挡输入并不表示画面没有球员。

原始广播媒体及本地合成展示保存在 ignored 缓存，仓库只保留清单、来源哈希和数字证据。下载使用有总字节上限的 HTTP Range，每个选中成员检查 ZIP CRC 和 SHA256，不把部分下载声明为完整归档 SHA 校验。

实际增量下载为 25,982,174 bytes（24.78 MiB）。[最终清单](../data/public_holdout_v1/ts_worldcup_holdout.json)记录 120 张图像、120 份原始 H 的 CRC/SHA、模板转换和投影覆盖；与旧 TS 80 帧的源成员及文件 SHA 无交集。左、右目标各入画 60 帧，中线目标入画 0 帧。这一轮没有覆盖中线场景。首帧记分牌及未能核实的比赛身份见[来源视觉记录](../data/public_holdout_v1/visual_source_notes.json)，不影响预先固定的选择。

## 预热与留出测宽

下面的宽度单位均为 `normalized_pitch_chart`，不是经实测验证的米。冻结目标之外的缺证据目标不能因此视作已完成场次标定。留出值由未参与冻结的帧单独测量；拒绝的留出帧保持拒绝，不用其他帧替换。

| 片段 | 接受预热帧 / 10 | 冻结模板宽度 | IMG011 留出 | IMG030 留出 |
|---|---:|---:|---|---|
| 2014 左侧 | 0 | 未冻结 | 拒绝 | 拒绝 |
| 2014 右侧 | 6 | 0.167354 | 相对冻结值差 1.816% | 拒绝 |
| 2018 左侧 | 10 | 0.154439 | 差 0.0722% | 差 6.135% |
| 2018 右侧 | 3 | 0.173680 | 拒绝 | 差 4.103% |

对应[2014 左](../outputs/public_holdout_v1/width_audit/2014_left.json)、[2014 右](../outputs/public_holdout_v1/width_audit/2014_right.json)、[2018 左](../outputs/public_holdout_v1/width_audit/2018_left.json)、[2018 右](../outputs/public_holdout_v1/width_audit/2018_right.json)审计均保留逐阶段拒绝原因和截断前分布。

相比之前两段全部拒绝，这批数据证明了固定门控下可以在部分实拍片段建立可重复的模板宽度。最完整的是 2018 左侧短片段，另两段存在留出拒绝。重复测量使用同一种图像观察与同一套公开标定，无法排除共同的模糊、边缘或标定系统偏差；没有独立实测宽度，三个通过案例也不能升级为“真实物理测宽成功”。

## 连续帧对照结果

120 帧包含 40 帧预热、80 帧直播评分，五种方法均零失败，所有入画目标均有 ROI 输出，没有缺失的可评分时序对。12 个稀疏缓存的像素审计通过，完成 320 次固定投影宽度检查。[输入与源码核验](../outputs/public_holdout_v1/input_and_source_check.json)确认 155 份执行源逐字节匹配 `refined-line-v2`，没有针对本轮片段调参。

下面是每段运动对齐后的法向位置变化，单位 px。对齐参考是相邻公开 H，数值越低表示相对这个参考的帧间变化越小，不是独立位置真值误差。每段每法均有 19 个相邻帧对参与评分。

| 片段 | 冻结全线 v1.1 | 剖面 EMA | 剖面自适应 | LSD 剖面自适应 |
|---|---:|---:|---:|---:|
| 2014 左侧 | 0.24686 | 0.24482 | 0.24460 | 0.24326 |
| 2014 右侧 | 0.20352 | 0.20343 | 0.22120 | 0.22226 |
| 2018 左侧 | 0.41325 | 0.41590 | 0.62794 | 0.54723 |
| 2018 右侧 | 0.57814 | 0.58195 | 0.57466 | 0.57452 |

剖面自适应在两段略有改善、两段退化。2018 左侧退化最明显：法向变化增加约 52%，对齐 alpha 变化从 0.14135 增至 0.19861（约 41%）；LSD 剖面自适应在同段也退化。剖面 EMA 在四段中的法向变化相对 v1.1 均在约 ±0.83% 内。这批留出数据支持继续保留兼容默认 `lsd/ema`，尚不支持把自适应路线推广为默认。

[2018 左侧逐帧跟踪诊断](../outputs/public_holdout_v1/tracking_diagnostic_2018_left.json)进一步确认：20/20 帧均有剖面拟合几何，IMG019–026 的 8 帧全部被运动对齐创新门控拒绝；其中 6 帧短时保持、2 帧超时回到投影，IMG027 才重新接纳观测。因而这段退化伴随已有观测被连续拒绝后的状态切换，不是剖面完全失检。没有独立几何真值，尚不能把所有被拒观测认定为正确；下一轮应优先核查运动不确定性与拒绝后的恢复机制，本轮保持阈值冻结以保存这份证据。

原生 1280×720、单个目标入画时，剖面 EMA 核心平均约 27.34–30.52 ms、P95 37.57–40.14 ms；v1.1 平均约 34.69–42.51 ms。这里只计核心处理，不含广告合成、编解码与网络，不代表完整 25/30 fps 直播验收，也不与另一轮或另一分辨率的耗时直接比较。

本轮定位消融沿用冻结 v1 的共同预热 profile：2014 左侧是显式 0.12 名义回退；2014 右侧、2018 左侧、2018 右侧目标分别估计为 0.167537、0.154439、0.173129，接受预热帧数为 10、10、8。其它离屏目标均为显式回退。它们与上文新版严格门控的 0、6、10、3 个接受帧属于两个分开的实验，不能互相替代；本轮不是新版预热门控与所有直播模块的单一端到端物理标定验收。

完整[按片段数字摘要](../outputs/public_holdout_v1/numeric_summary.json)、[比较表](../outputs/public_holdout_v1/per_clip_metrics.csv)、[逐帧数值](../outputs/public_holdout_v1/ts_worldcup/report.json)与[产物审计](../outputs/public_holdout_v1/ts_worldcup/artifact_checks.json)均保留。实际合成也存在真实前景 mask 缺失造成的球员被广告覆盖，不能当作完整直播合成效果验收；广播媒体只保留在本地缓存，未纳入仓库发布入口。

## 可复现方式

使用新输出目录，避免覆盖已经固定的选择与结果。克隆仓库后，运行下列命令恢复本地媒体并生成新的清单副本：

```text
python scripts/data/prepare_public_holdout.py --output outputs/public_holdout_reproduce/data/manifest.json
python scripts/audits/audit_width_warmup.py --manifest outputs/public_holdout_reproduce/data/width_2014_left.json --output outputs/public_holdout_reproduce/width_2014_left.json
python scripts/audits/audit_width_warmup.py --manifest outputs/public_holdout_reproduce/data/width_2014_right.json --output outputs/public_holdout_reproduce/width_2014_right.json
python scripts/audits/audit_width_warmup.py --manifest outputs/public_holdout_reproduce/data/width_2018_left.json --output outputs/public_holdout_reproduce/width_2018_left.json
python scripts/audits/audit_width_warmup.py --manifest outputs/public_holdout_reproduce/data/width_2018_right.json --output outputs/public_holdout_reproduce/width_2018_right.json
python scripts/evaluation/run_refined_compare.py --suites real --real-manifest outputs/public_holdout_reproduce/data/manifest.json --real-warmup-frames 10 --output outputs/public_holdout_reproduce/replay
python scripts/audits/audit_refined_artifacts.py outputs/public_holdout_reproduce/replay
```

每段测宽审计使用 IMG001–010 预热、IMG011 与 IMG030 留出，门限与上一轮相同。时序对照复用现有五方法，并让所有全线候选装载同一份冻结基线预热 profile，避免宽度差异混进定位比较。新测宽门控的审计结果单独记录；用于演示的显式名义回退不能写成估计成功。

公开 H 仅用于事后运动对齐代理，算法实例各自从图像估计运动。没有独立位置或像素真值，因此不报告“真实白漆分割准确率”或“广告侵线真值率”。小样本的帧间变化比较也不能证明对所有比赛场况都有效。本轮不使用这些留出片段反调参数，不重新运行 GPU 性能实验。
