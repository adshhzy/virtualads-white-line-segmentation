# 外部投影端点接入白线保护模块

上游提供广告合成前的原图、三条观察父线和三个保护子段。核心在本帧证据支持的位置放置子段条带并同步返回 ROI。`torch_parallel` 使用法向亮度剖面投票和稳健拟合，`opencv` 使用分块 STD-LSD 及线段采样拟合。

<a id="virtualads-adapter"></a>

## 在 VirtualAds 的 PipeOutProcess 中接入

已有输出进程可沿用 `_init_white_line_protection`、`_white_line_geometry`、`_apply_white_line_protection` 三处接点。在使用 CUDA 的输出子进程内创建实例，在分配给该进程的设备上预热，并在每个主镜头帧取得本场几何快照。将同一帧的 `attach_protection` 返回值交给广告渲染器。外部已经提供像素端点时，可直接使用下文的 `process_projected`。

| 主系统配置项 | 直播合批配置 | 作用 |
| --- | --- | --- |
| `white_line_backend` | `"torch_parallel"` | 在 CUDA 上使用 PyTorch 原生算子。 |
| `white_line_retry_rejected_targets` | `True` | 父线失败或目标一端支持不足时，按子段证据复核。 |
| `white_line_retry_blurred_targets` | `True` | 常规子段因支持不足失败时，允许较宽的观测剖面验证弱线。输出仍取子段投影宽度。 |
| `white_line_merge_target_reviews` | **`True`，需要显式设置** | 预先把父线、常规和模糊子段候选合批，再按原规则选择结果。适配器默认值是 `False`。 |
| `white_line_width_m` | 本场实测或指定的完整物理线宽 | 适配器的 `freeze_widths(fallback_widths=...)` 使用此值，缺省为 0.12 米。三个 ID 可分别给值。只调像素核心入口的系统直接传像素宽度。 |

底层构造器显式设置 `processing_mode="independent"`、`independent_correction_mode="evidence"`、`diagnostics_level="minimal"`。`retry_rejected_targets` 和 `retry_blurred_targets` 属于构造器，`lsd_backend` 和 `merge_target_reviews` 属于 `observer_options`。切换到 CPU 时选 `{"lsd_backend": "opencv"}`，同时关闭两项复核，移除合批选项。上游只需提供本帧投影和原图，调用方收到结果后再复用输入缓冲。[GPU 最小调用](../README.md) · [可执行的 1080p 两帧示例](../core/README.md)

### 运行完整输出子进程示例

从仓库根目录运行。示例创建一个真实的 Python 输出子进程，直接调用独立核心。输入由脚本生成，包含 1080p 原图、本场共享线段表、每帧标定、前景与台标 mask，以及两路不同的广告参数。[完整 PipeOutProcess 示例](../examples/pipe_out_process_demo.py)

```shell
python -m pip install ./core
python examples/pipe_out_process_demo.py --device cuda:0
```

默认使用已安装的 CUDA 版 PyTorch，开启 `independent + evidence`、常规及模糊子段复核、`merge_target_reviews=True` 和 `diagnostics_level="minimal"`。将 `--device` 换成输出进程实际分配的 GPU。加 `--output outputs/pipe_out_preview` 可把三个主镜头帧的参考合成 PNG 写到新目录。CPU 上用 `python examples/pipe_out_process_demo.py --backend opencv` 验证相同的接入接口，Torch 专用的复核和合批随之关闭。

| 帧号 | 情形 | 每路预期白线 ROI |
| --- | --- | ---: |
| 0 | 无畸变，`process()`，中线入画 | 1 |
| 1 | 无畸变，`process()`，中线和左禁区前沿入画 | 2 |
| 2 | 同一机位加径向畸变，`process_projected()` 在原图拟合直线 | 2 |
| 3 | 非主镜头，跳过白线调用 | 0 |

**合入位置**

1. 将示例 `_init_white_line_protection()` 和 `_device_context()` 对照放到实际输出子进程，按实际输入尺寸预热一次，在原有 `finally` 中关闭。现网适配器的合批缺省值为 `False`，部署时在主配置显式设置 `white_line_merge_target_reviews=True`。
2. 对照 `_white_line_geometry()`、`_white_line_targets()` 和 `_distorted_straight_lines()` 接入本场点表与原图标定。后者同时保留了父线无效时复用子段观察，以及超宽近景按真实投影宽度绘制的处理。
3. 在原有输出缓冲按 `frame_id` 取出原图后、遍历输出路之前，同步调用一次 `_apply_white_line_protection()`。用返回字典中的 `mask_coor_list` 加入本帧台标，按各路广告参数发送。无标定或定位调用异常时，适配函数沿用原本的前景数据；异常写日志。
4. 示例的 `run_demo()`、`demo_packets()`、`multiprocessing.Pipe` 和预览图服务于本地验证。生产继续使用已有共享内存、按帧输出缓冲、`send_data()` 二进制协议及 GPU 渲染器。示例接收端逐路检查帧号、广告参数、前景/台标、白线 ROI 尺寸和其覆盖的图像像素；演示进程的整帧管道传输不用于定位耗时评测。

### 使用本场场地表

按同一快照读取 `shared_line_world_coords_3D`。下表均为 **Python 从 0 开始的索引**，对应原系统模板的顺序。中线取整条父线定位，仅保护中圈内的部分。左右禁区前沿同理。

| ID | 23 条线段表的父线行 | 57 点表的父线端点 | 57 点表的子段端点 |
| --- | ---: | --- | --- |
| `center_midline` | 12 | (1, 28) | (31, 34) |
| `left_penalty_front` | 1 | (4, 24) | (30, 33) |
| `right_penalty_front` | 4 | (5, 25) | (32, 35) |

在 23 条线段表中，这三行提供父线，表内缺少弧线和中圈与父线相交的六个点。当前适配器从本场父线中点沿端点方向截取业务子段，中线偏移为 −9.15、+9.15 米，两个禁区前沿均为 −7.32、+7.31 米。如本场拟合器已输出实际交点，传 `segments_world` 覆盖该构造。也可通过 `data_dict["parent_segments_world"]` 和 `data_dict["segments_world"]` 同时提供三条父线和三个子段。世界坐标须与本帧 `w2c` 的原点、轴向和单位一致。

### 原图有镜头畸变时

1. 使用本帧 `K`、`w2c`、`dist_coeffs` 将子段的两个端点和物理漆边正向投影到带畸变的原图。连接子段端点得到目标直线，沿它的图像法向测两侧投影漆边的间距，即两端完整像素线宽。
2. 将父线的投影端点投到这条目标直线的轴上，取包含整个子段的区间。父线投影不可用而子段有效时，可用子段作为观察范围。这一步满足核心对父子共线和包含关系的校验。
3. 调用 `process_projected(original_bgr, frame_id, 0.0, priors=targets_px, parent_priors=parents_px)`。保留原图和每个目标的一条直线。强畸变时真实漆线的弯曲部分仍可能与直线有残差。像素入口接受的线宽上限是 64 px；原适配器对超宽近景单独保存真实宽度，在定位后按真实宽度生成保护条带。

无畸变且提供针孔标定时，现有适配器调用 `process(frame, frame_id, timestamp_ms, K=K, w2c=w2c, parent_segments_world=parents, segments_world=targets)`。该入口要求本场线宽已冻结。像素入口的 104 张耗时数据对应上面第 3 步，适配器正向投影及广告渲染另计。

## 1. 对外入口

独立安装用 `python -m pip install ./core`。OpenCV、原生 PyTorch 和多线程同步包装器都在核心包中。需要手写 CUDA 后端或配置内部多进程池时，在同一环境安装 `python -m pip install ./core ./extras`。

部署时复制 `core/white_line/` 至应用的 Python 包目录，或在本仓库根执行 `python -m pip install .`。假如复制到 `main_app/white_line/`，下例的导入前缀改为 `main_app.white_line`。应用进程与派生工作进程使用同一个包名。完整目录边界见 [代码库结构](REPOSITORY_STRUCTURE.md)。

上游每场重新拟合场地后，可以用新坐标投影本场父线和子段，每帧传入 `parent_priors` 和 `priors`。若由本模块负责投影，把拟合后的地面坐标作为 `parent_segments_world` 和 `segments_world` 传入构造器，使用已标定的 `process()` 入口。[场次参数与世界坐标示例](FULL_LINE_LSD.md#数据与几何约定)

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter

core = FullLineSegmenter(
    processing_mode="ordered", estimate_motion=False,
    independent_correction_mode="evidence",
    retry_rejected_targets=True, retry_blurred_targets=True,
    diagnostics_level="minimal",
    observer_options={"lsd_backend": "torch_parallel", "merge_target_reviews": True},
)
core.start_observers(frame_shape=(1080, 1920, 3))
processor = SynchronousOrderedSegmenter(
    core,
    processing_mode="ordered",
    first_input_seq=0,
    max_reorder=3,
    max_in_flight=5,
)
```

此示例从有序模式起播，以便演示同步重排。独立起播时将包装器的 `processing_mode` 改为 `"independent"`，核心保留 `"ordered"` 使业务可以切回平滑。同一个镜头流复用同一个 `processor`，允许多个外部线程同时进入。每次调用同步阻塞，直接返回本帧 `ProtectedFrameResult`；没有对外 Future、回调或后台取结果接口。全部直播请求经包装器进入，不与 `core.process*()` 旁路混用。多场比赛、并行摄像机流应使用独立实例和历史。

外部投影入口的完整调用形式为：

```python
result = processor.process_projected(
    frame_bgr, frame_id, timestamp_ms,
    input_seq=input_seq,  # 有序模式下，由上游在分发任务前分配
    shot_seq=shot_seq,
    motion_from_input_seq=None,
    priors=target_priors,
    parent_priors=parent_priors,
    scene_id="main-camera:shot-0",
    occlusion_mask=None,
    calibration_confidence=1.0,
    force_cut=False,
    motion_h=None,
)
```

前三个参数可按位置传入，其余均为关键字参数。`priors` 必须提供。包装器还按模式校验任务序号和镜头序号，详见下表。该入口在代码中标记为 `image_diagnostic`，含义是只接收像素几何、不宣称完成了物理测宽；它使用与相机入口共享的观察、拟合和保护路径，可以作为原系统已经完成投影时的业务入口。

### 输入合同

| 参数 | 数据与约束 |
|---|---|
| `frame_bgr` | NumPy `uint8`、`(H,W,3)`、BGR 原始帧；不要求固定为 1080p。输入的是合成广告之前的画面。 |
| `frame_id` | 整数，表示源视频帧身份；主镜头中断调用后可以跳号。 |
| `timestamp_ms` | 必填非负有限数，单位毫秒。独立模式无源 PTS 时可传 `0.0`。有序模式使用源 PTS，同镜头的帧编号和时间戳按源顺序严格递增。 |
| `priors` | 需要保护的有限子段，按固定目标 ID 索引的字典，详见下文。 |
| `parent_priors` | 可选，同格式的观察父线。子段必须与同 ID 父线共线、且完整包含于父段内。不传时以 `priors` 同时作为观察范围，不能获得截图以外的父线证据。 |
| `scene_id` | 非空字符串。镜头身份变化会清除有序几何历史；不要逐帧变化。 |
| `occlusion_mask` | 可选，`(H,W)` 实数数组；非零像素排除于观察证据。可使用 `uint8` 的 0/255；它不是最终合成用的归一化 alpha。 |
| `calibration_confidence` | `[0,1]`，默认 1。低于配置门限时不输出有效保护；默认门限 0.5。 |
| `force_cut` | 切镜/重入时显式清除旧几何历史。独立模式不依赖跨帧历史。 |
| `motion_h` | 可选，`3×3` 图像运动矩阵，将上一次成功处理帧的原图坐标映射到本帧，供有序历史对齐。独立模式不使用其运动信息，但仍拒绝非法矩阵。 |
| `input_seq` | 有序模式必填，前置并行工作之前分配的连续非负任务序号，只覆盖实际会提交模块的主镜头任务。独立模式可省略。 |
| `shot_seq` | 有序模式必填，非负镜头段序号，按源顺序不能递减；切镜增加。独立模式可省略。 |
| `motion_from_input_seq` | 同镜头提供 `motion_h` 时，必须指向上一次成功处理的 `input_seq`。不传运动矩阵时可以省略。 |

图像、端点、线宽、遮挡 mask 和运动矩阵必须属于同一帧、同一图像坐标系。带畸变原图使用正向畸变后的端点和上文的单直线构造。如果外部改变了图像尺寸或进行了裁剪/缩放，必须同步变换所有端点、宽度和遮挡 mask。

### 父线、子段与像素宽度

```python
parent_priors = {
    "center_midline": {
        "endpoints": [[960.0, 100.0], [960.0, 1000.0]],
        "widths": [3.0, 7.0],
    },
}
target_priors = {
    "center_midline": {
        "endpoints": [[960.0, 450.0], [960.0, 650.0]],
        "widths": [4.56, 5.44],
    },
}
```

- `endpoints` 形状为 `(2,2)`，顺序是 `[[x0,y0],[x1,y1]]`，单位为原图像素，数值有限、两点不重合。
- `widths` 形状为 `(2,)`，分别对应两个端点处、沿投影直线法向的**完整白漆宽度**，不是半宽，也不是搜索区域宽度。当前像素入口要求 `0 < width <= 64`。随透视变化时分别提供两端宽度；父、子段宽度由外部以相同物理线宽投影得到，接口不会替调用方检查或修复其物理一致性。
- 可选 `uncertainty_px` 为非负有限数，默认 2，记录到投影诊断；它不是任意放宽检测门限的开关。
- 保留完整投影端点，即使端点位于画面之外。模块会裁剪可见观察区、忽略完全离屏父线，并仅输出画内 ROI。不要为节省计算直接截断父线而忘记重算端点宽度和子段关系。
- 父线提供位置和方向证据，子段限定广告保护范围。子段完全离屏时该项没有 ROI。独立模式跳过该父线的定位，有序模式仍可用入画的父线更新历史。

目前业务层固定支持三个 ID：

| ID | 对应物理直线及默认业务子段 |
|---|---|
| `center_midline` | 整条中场线；保护中圈内子段 |
| `left_penalty_front` | 左禁区前沿直线；保护弧顶下规定子段 |
| `right_penalty_front` | 右禁区前沿直线；保护弧顶下规定子段 |

每帧可直接提交三个 ID，由模块判断有限子段的条带是否与原图相交。两端都位于画外的子段仍可能横穿画面。字典也允许缺项，缺失 ID 返回不可用目标。未知 ID 会报错。通用低层 `observe_full_line()` 可观察其他方向的直线，新增业务目标需要单独扩展固定 ID、状态及输出容量。

`parent_priors=None` 与 `parent_priors={}` 不等价：前者复用 `priors` 作为父线，后者明确表示没有父线。如果 `priors` 中有子段而显式父线字典缺少其同 ID 父线，接口会报错，不会自动补回。

**此像素入口不需要 `width_profile`、相机矩阵或调用模块的测宽预热。** 即使核心已经加载了 `width_profile`，`process_projected()` 仍完全采用本次输入的 `widths`，不会用档案自动补充、替换或修正它们。外部负责按场次确定物理线宽，并计算本帧父/子段投影宽度。直播的图像观测仅修正位置和方向，不用本帧测宽覆盖输入宽度。若改用 `processor.process(..., world_to_image=H)` 或 `K/w2c` 相机入口，才需要冻结线宽档案及世界坐标线段；详情见 [FULL_LINE_LSD.md](FULL_LINE_LSD.md)。

### 当前保护和独立修正配置

`FullLineSegmenter` 当前默认 `protection_policy="strict"`、`margin_px=feather_px=end_margin_px=0`、`inside_feather_px=0`，在校正后的有限几何条带内完整保留像素，范围外 alpha 为零。输入 bbox 上下文不自动成为保护。`inside_feather_px=0.5` 是向内过渡的可选消融，细线可能没有完整保护核心，所以不默认开启。

单帧贴线精度优先时，在构造器设置 `processing_mode="independent", independent_correction_mode="evidence"`。观察器在父线投影附近搜索。启用子段复核时，也会检查目标两端的内点分布。通过验收的直线校正作用于规定子段；画边模糊短段只有平移证据时，沿法向最多移动画内最小投影半宽。子段长度和两端投影宽度沿用输入。缺少有效观测时回退本帧投影。[Torch 子段复核规则](../core/README.md)

独立模式的库默认策略 `bounded` 按置信度缩放几何校正，并受 `independent_correction_px=4.0` 和 `independent_correction_width_ratio=2.0` 约束。校正量超过上限的 75% 后进入连续 tanh 饱和区。仅在该策略中，像素上限设 0 表示纯投影，设 `None` 恢复旧独立单帧修正。有序模式沿用原有位置跟踪。

这些参数在核心构造时设置，不能通过包装器逐帧修改；兼容旧 expanded 默认需显式恢复三项旧边距和旧独立修正。旧独立 `protection_alpha()` 与 `ProtectedWhiteLineSegmenter` 仍默认 expanded。完整定义、兼容代码和测试边界见 [STRICT_PROTECTION_BAND.md](STRICT_PROTECTION_BAND.md)。

## 2. 返回合同

返回 `ProtectedFrameResult`，不是字典或合成后图像。

| 顶层字段 | 内容 |
|---|---|
| `frame_id`, `timestamp_ms`, `scene_id` | 输入帧身份，用于和广告、原图、输出帧匹配。 |
| `frame_shape` | 原始帧形状 `(H,W,3)`。 |
| `regions` | 固定三个目标的 `ProtectedRegionResult` 列表，包含不可用目标。通过 `region_id` 查找，不假设只有可见目标。 |
| `timings_ms` | 核心内部阶段计时，包含观察资源等待；进程模式还有输入复制、帧资源等待等。端到端时延在公开调用两侧测量。 |
| `diagnostics` | 处理模式、每条父线观察及历史使用等；同步包装器追加 `diagnostics["ordering"]`，包含排序等待和同步调用计时。 |

```python
for region in result.regions:
    if region.protection_alpha is None:
        continue
    x0, y0, x1, y1 = region.bbox
    alpha = region.protection_alpha  # float32, (y1-y0, x1-x0)
    geometry = region.protection_geometry
    # geometry.p0/p1 为全图坐标；width0/width1 为像素完整宽度。
```

| 区域字段 | 内容 |
|---|---|
| `region_id` | 固定目标身份。 |
| `bbox` | 原图坐标 `(x0,y0,x1,y1)`，右/下边界不包含；不可用时可能为 `None`。 |
| `status` | 如 `protected`、`out_of_frame`、`calibration_untrusted`。低标定置信时可能保留 bbox，但 alpha 全零；下游不能只检查 bbox。 |
| `protection_alpha` | ROI 局部 `float32`、范围 `[0,1]`。1 保留**当前原视频像素**，0 允许广告；当前默认 strict 为几何内 1、外 0，可选向内过渡产生分数值。不可用时为 `None`。 |
| `protection_geometry` / `geometry` | 修正后有限子段，`LineGeometry`，端点为原图坐标；宽度保持本帧输入子段的投影宽度。 |
| `raw_protection_alpha` | 同一 bbox 内未经位置修正的投影基线，供对照，不应与修正 alpha 再做 max。 |
| `raw_protection_geometry` | 未修正的子段投影几何。 |
| `projected_endpoints` | 输入投影子段端点。 |
| `visible_mask` | 此主入口为 `None`，旧像素可见性接口另行保留。 |

`status="protected"` 表示有可用于合成的保护条带；无可靠观察也可使用投影或历史回退。检查 `result.diagnostics["parents"][region_id]` 中的 `observation_used`、`history_used` 和观察诊断，不用 status 当检测置信度。

输入为借用：从开始等待到同步调用返回，调用方不得修改或复用上述输入缓冲。返回结果中的 alpha 为调用方独立持有，后续调用、切换模式、关闭不会改写已返回数组。可调用 `result.compose_protection_alpha()` 分配并合并一张原图大小的 float32 白线保护图；生产渲染器直接消费 ROI 时可省去这张全图中间数组。

## 3. 多线程同步调用与模式切换

| 行为 | `ordered` | `independent` |
|---|---|---|
| 外部线程 | 多线程同步进入，各自等待并返回自己的帧 | 相同 |
| 顺序 | 按连续 `input_seq` 恢复源顺序，核心逐帧执行 | 不等待源顺序，不读写时序历史 |
| 平滑 | 有有效运动时先对齐历史，再融合位置/方向 | `evidence` 使用本帧验收通过的拟合；库默认 `bounded` 使用带上限的置信加权修正 |
| 缺少可靠观察 | 有条件短时保持运动预测，再回归投影 | 本帧直接采用投影回退 |
| 资源等待 | 排序、准入和内部资源均可能等待 | 无排序等待，内部帧/观察资源仍可能等待 |

有序模式的 `input_seq` 必须在前置并行计算之前分配。例如源视频主镜头帧编号为 100、101、175，提交任务序号仍是 0、1、2。没有提交的非主镜头帧不能留下序号空洞；已经分配的提交任务不能因迟到被静默丢弃。`shot_seq` 在离开主镜头再返回、真实切镜或运动参考断开时按业务切镜规则更新，时间戳间断也会触发核心重置。

同镜头的像素入口不会自动从 H 计算运动，因为此入口没有 H。要获得运动对齐平滑，可提供 `motion_h` 并设 `estimate_motion=False`；或显式允许核心图像运动估计 `estimate_motion=True`，其额外计算包含在模块耗时中。保持 `estimate_motion=False` 且不提供运动时，不能声称历史被运动对齐。变更同 ID 的物理目标或球场模板时，像素接口无法识别其业务语义，必须切镜重置或重建实例。

### 防止前置线程池死锁

包装器能为缺失的前序帧保留内部准入能力，但不能让尚未被前置线程池调度的帧进入。例如只有三个前置线程，都阻塞在序号 1、2、3，而序号 0 排在它们之后的执行队列里，就永远无法推进。三帧乱序上限下，必须让缺失前序任务也有机会运行；示例用最多四个调用线程处理包含完整连续区间的四帧批次，不在单个线程先阻塞调用晚帧、再准备调用早帧。

原系统无需照搬示例线程池。保留现有多线程，只保证所有承诺提交的帧都能被调度、无序范围不超过 `max_reorder=3`、并发输入缓冲总量受控。包装器只保证核心执行和状态提交顺序；操作系统可能改变各线程观察到返回的先后，下游按帧身份匹配并按编码需求排序。

### 空闲时切换模式

```python
# 业务先停止提交新帧，并收齐所有在途调用结果。
processor.set_processing_mode("independent")

# 独立模式可以省略 input_seq/shot_seq/motion_from_input_seq。
result = processor.process_projected(
    image, frame_id, timestamp_ms,
    priors=target_priors, parent_priors=parent_priors,
)

# 再次停止提交并收齐全部结果；指定下一张任务的连续序号。
processor.set_processing_mode("ordered", first_input_seq=next_input_seq)
# 后续每次重新提供 input_seq、shot_seq；首帧清除旧位姿历史。
```

核心构造保持默认 `processing_mode="ordered"`，通过包装器选择独立模式，才能随后切回有序模式。包装器不支持每帧传入 `processing_mode=`；仍有活动或等待请求时切换会明确报错。普通构造参数、并行规模和后端在创建进程时固定，变更它们应收齐请求后关闭并重建。

## 4. protection_alpha 接入广告合成

观察遮挡与最终前景保护是两份职责：`occlusion_mask` 防止球员/裁判/球门等干扰定位；最终合成仍需原系统提供**覆盖完整人物的前景 alpha**。仅传观察遮挡 mask，不会自动保护整个球员。

记白线保护为 `P_line`，完整前景为 `P_fg`，已投影广告的 alpha 为 `A_ad`：

```text
P = max(P_line, P_fg)
A_effective = A_ad * (1 - P)
output = original * (1 - A_effective) + warped_ad * A_effective
```

所有合成 alpha 均为 `[0,1]`，不要把 0/255 的观察 mask 直接当归一化 alpha。不同保护区域按最大值合并，不相加、不相减；不要再乘 `visible_mask` 造成缺漆孔洞。当前默认条带没有外部羽化，生产渲染器必须保持 `mask_radius=0`；如显式启用向内过渡，也不得再次模糊或外扩。

### 可运行的 CPU 参考

```python
from white_line.protection_compositing import composite_ad

line_alpha = result.compose_protection_alpha()
output_bgr, effective_ad_alpha = composite_ad(
    frame_bgr,
    warped_ad_bgr,       # 外部已投影到原图大小，BGR uint8
    warped_ad_alpha,     # 外部已投影，原图大小 float32 [0,1]
    line_alpha,
    foreground_mask=foreground_alpha,  # 原图大小 float32 [0,1]
)
```

这是便于核验合成语义的 CPU 参考，会分配全图中间数组，不替代原系统广告 warp、模糊、畸变、版位路由或 GPU 渲染。示例不将这些耗时计为白线检测耗时，也不以它证明生产实时性。

### 接回已有 VirtualAds 渲染器

```python
from white_line.protection_compositing import (
    make_protection_renderer,
    render_with_protection,
)

# 初始化一次；owner/base_options/回调仍来自原系统。
renderer = make_protection_renderer(owner, base_options, device="cuda:0")

# renderer 串行复用，并遵守原系统源帧顺序及相机历史更新要求。
# 不要直接从四个检测线程并发/乱序调用它。
output_bgr = render_with_protection(
    renderer,
    frame_ad_data,       # 本帧原有广告/相机业务字典
    frame_bgr,
    imgs_raw,            # 原系统广告素材
    result.regions,
    reject_repeated=True,  # 首次和后续 attachment 都启用循环积累检查
    foreground_items=[
        {"bbox": (0, 0, frame_bgr.shape[1], frame_bgr.shape[0]),
         "mask": foreground_alpha},
    ],
)
```

`make_protection_renderer()` 创建 `virtualads.ImageRenderer(..., mask_radius=0)`，保留业务 owner 提供的相机运动/Gaussian 回调；调用 helper 时不要再传 `mask_radius`，即使显式传 0 也会拒绝。导入本模块本身不强制安装 Torch 或原系统。已有合适 renderer 时，也可用 `attach_protection(frame_ad_data, result.regions, foreground_items=...)` 将归一化 `{"bbox": ..., "mask": ...}` 追加到 `mask_coor_list`，再走既有渲染调用。新接入建议传 `reject_repeated=True`。该函数保留本帧原有 mask，逐项独立复制，不修改调用方字典。

独立分割可以乱序完成，不代表原系统 renderer 可以乱序更新相机/模糊历史。将分割结果按本帧身份交回原系统，依照原系统源帧顺序合成及更新历史；仅加一把锁保证串行、却按到达顺序渲染，也可能不满足该要求。本文 GPU 片段依据已有渲染接口及父项目源码核对；本次便携和 native 示例执行的是 CPU 参考合成，没有重新运行 GPU 渲染性能验证。

每帧从本帧原始广告字典调用一次 `attach_protection()`；不要把上帧返回字典递归作为下帧输入，否则旧白线 mask 会积累。`reject_repeated=True` 从首次 attachment 启用后，会标记返回字典并拒绝其再次进入（即使修改了 frame_id）；默认 False 保持兼容，不自动识别未标记缓存。前景可以原本就在 `mask_coor_list` 中，也可通过 `foreground_items` 添加，避免重复做额外羽化。

白线保护不涂白：缺漆处会保留原草地，因而仍可能出现草地槽。严格几何宽度、位置修正和真实漆边覆盖应单独验收，不能通过查看连续条带就判定视觉问题全部解决。

## 5. 完整示例与运行

从源码仓库根目录执行，`python` 替换为原系统使用的解释器。业务示例位于 `examples/`，部署源码位于 `core/white_line/`。

```text
python -m pip install -e .
python examples/projected_endpoints_demo.py --help
python examples/projected_endpoints_demo.py --output outputs/projected_endpoints_demo
```

默认示例使用不要求编译的 Python/线程路径，生成 1080p 原图、外部投影父/子线、投影线宽、前景及已 warp 广告，演示 `ordered → independent → ordered`。每个阶段以最多四个外部调用线程模拟批内乱序，所有帧都同步获得结果，在切换前收齐结果，最后释放资源。线程池属于调用方示范，本模块方法仍同步。合成数据验证接入合同，不是真实比赛性能或标定精度验证。

默认 `--frames-per-phase 12`，三个阶段共 36 帧；各阶段按四帧批次逆序提交，批次轮换单线、双线、三线输入，源 `frame_id` 从 10000 开始并有跳号，提交 `input_seq` 连续，包含镜头段变化。运动来自外部生成的已知变换，不运行相机参数估计。可用 `--width`、`--height` 改画面大小。输出目录已存在时拒绝覆盖，请为新运行选择新目录。

产物包括：

- `report.json`：各帧身份、模式、状态、几何、等待/计算耗时和验证记录。
- `index.html`：原图、未保护广告合成、保护后合成及保护 alpha 的本地查看页。
- `reviews/{ordered_before,independent,ordered_after}/{00000,00004,00008}/`：默认每批首帧的 `original.png`、`unprotected.png`、`protected.png`、`protection_alpha.png`、`projected.json`，共九组。

融合时优先阅读脚本中这几个可复用边界：`ExternalProjectedFrame` 是外部输入包，`create_processor()` 初始化资源，`process_external_frame()` 在调用方线程同步处理本帧，`composite_external_ad()` 演示 CPU 合成，`run_demo()` 仅组织示例。把外部输入包接到真实数据源，保留同步处理边界；不把合成数据生成器带入生产。

此前已运行的 1080p 接入合同示例（策略及源码以对应报告为准，不作为本次 strict 效果对照）：[便携版查看页](../outputs/projected_endpoints_integration_release/python/index.html)、[便携版逐帧报告](../outputs/projected_endpoints_integration_release/python/report.json)、[native-process 逐帧报告](../outputs/projected_endpoints_integration_release/native/report.json)。两种运行各 36 帧，完整保留逐帧记录；这些是合同演示，报告明确标注不作为性能 benchmark。

早期接入合同的[验证记录](../outputs/projected_endpoints_integration_release/validation.json)核对示例源码 SHA、72 次同步调用和两模式切换；两条运行路径的 36 帧几何/状态及 36 对审阅 PNG 均完全一致。完整普通回归与原生预加载回归各通过 612 项，其中包含新增的 5 项接入测试；日志分别为[普通回归](../outputs/projected_endpoints_python_tests.txt)、[原生回归](../outputs/projected_endpoints_native_tests.txt)。检测核心和冻结基线未修改；这里没有重测原系统 GPU 渲染。

可选原生多进程配置：

```text
python scripts/development/build_native_lsd.py
python examples/projected_endpoints_demo.py --runtime native-process --output outputs/projected_endpoints_demo_native
```

示例回归测试位于 [test_projected_endpoints_demo.py](../tests/integration/test_projected_endpoints_demo.py)，可单独执行：

```text
python -m unittest discover -s tests -t . -p test_projected_endpoints_demo.py -v
```

strict C 栅格是 ABI 1 的新增能力，旧二进制不能因 ABI 相同而沿用；源码更新后显式重建并检查 `backend_status()["strict_raster_available"]`。显式 `raster_backend="native"` 缺 strict 能力会报错，`"auto"` 回退 Python strict，默认策略不会变成 expanded。构建需要现有兼容 C 编译器，可用 `--compiler` 指定；不会在直播调用中自动编译。为当前 CPU 编译的 `--native-cpu` 二进制不可直接拷贝到其他机器。Windows 多进程创建必须放在 `if __name__ == "__main__":` 保护内；示例已遵守。

在已有原生构建的部署机上，独立模式可显式配置：

```python
core = FullLineSegmenter(
    estimate_motion=False,
    independent_workers=4,
    observer_workers=3,
    observer_execution="process",
    observer_granularity="auto",
    tile_group_size=2,
    diagnostics_level="minimal",
    raster_backend="native",
    observer_options={"backend": "native", "compute_uncertainty": False},
)
# 两种模式的资源分别预启动；仅准备进程/缓冲，不伪造直播帧。
for mode in ("ordered", "independent"):
    core.start_observers(
        processing_mode=mode,
        frame_shape=(1080, 1920, 3),
        occlusion_dtype="uint8",
    )
```

该配置对应早期 CPU 原生后端的独立模式测试。当前 NVIDIA 集成采用本页开头的 Torch 配置。有序模式的排序等待另计。迁入原系统后，在目标 CPU、并发规模、可见线长、输入缓冲及 GPU 合成负载下复测，见 [观察进程比较](OBSERVER_WORKER_COMPARISON.md) 和 [性能配置](TILE_GROUPS.md)。

示例同时预启动两套模式资源，以展示切换时无需临时启动；有序观察进程与独立帧进程中的观察资源会同时驻留，资源占用高于只使用独立模式的配置。生产按预算决定是否同时预启动；若采用按需启动，首次创建资源的耗时必须计入实际延迟。

## 6. 生命周期与失败处理

| 接入现象 | 核查位置 |
| --- | --- |
| 首次主镜头调用耗时数十秒 | 确认在实际输出进程和目标 GPU 上先执行了一次 `start_observers`，并在直播时复用该实例。 |
| 合批开关已填但初始化失败 | `retry_rejected_targets=True` 依赖 `torch_parallel` 和 `independent_correction_mode="evidence"`；`retry_blurred_targets` 和 `merge_target_reviews` 均依赖第一项复核已开启。检查输出进程初始化日志。 |
| 提示 `Image child must lie on its explicitly supplied parent` | 检查同一 ID、坐标系及快照。带畸变时先按子段弦方向构造包含子段的父线，再传像素端点。 |
| 主镜头返回保护但看起来只贴着投影 | 逐帧查 `diagnostics["parents"][region_id]` 的 `observation_used`、`observation_scope` 及 `observation` 的原因。`raw_protection_alpha` 可与修正结果对照。 |
| 参考表低于 10 ms，实机调用超过 | 同时记录含栅格化墙钟和逐帧扣除栅格化的耗时；按可见线数、是否传遮挡及并发数分别聚合。在包装器外测量还包含排序等待，把这些值与同口径指标比较。[计时与实测](TORCH_PARALLEL_LINE.md#live-104) |


- 停机/替换实例前停止新提交，收齐在途结果，再 `processor.close()`；默认连同核心资源一起关闭。关闭后不可通过模式切换复活。
- 有序模式重复序号、超出乱序约定、错误运动参考均明确报错，不静默跳帧。核心调用失败不推进该序号；业务应处理原因并重试同一任务，而不是让后帧绕过。
- 可以配置 `wait_timeout_s` 监测缺失前序任务。等待超时会中止该包装器流并唤醒等待调用，不是丢弃超时帧继续。恢复需要明确修复任务/重建入口及序号水位；不要把异常吞掉后假装完整处理成功。
- 独立模式没有源顺序等待，但仍受常驻帧槽位和观察资源约束。外部限制线程数和在途缓冲，不把无限堆积当吞吐扩展。
- 保留 `frame_id` 映射、原图与广告素材直到本帧合成结束；检测结果返回顺序不等于源视频输出顺序。

验收应同时检查全部帧都有结果、输入不被修改、ROI 与原图对齐、宽度未被图像测宽覆盖、镜头历史不串流、人物完整保护、缺漆草地槽及线外多保护。检测耗时、排序等待、内部资源等待和广告合成耗时分别报告，完整调用延迟保留全部等待。
