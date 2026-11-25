# 外部投影端点接入白线保护模块

本文用于将子项目接回 VirtualAds：外部系统提供当前帧、整条白线的投影端点和像素线宽，以及需要保护的有限子段；本模块完成局部采样、LSD、稳健拟合、可选时序稳定和保护 alpha 生成。相机估计、解码、广告版位投影、编码仍由原系统负责。

可运行示例：[projected_endpoints_demo.py](../examples/projected_endpoints_demo.py)。供 coding agent 执行迁移的入口：[AGENT.md](../AGENT.md)。已有接口不需要为了运行此示例修改检测算法或冻结历史基线。

## 1. 对外入口

独立安装用 `python -m pip install ./core`。OpenCV、原生 PyTorch 和多线程同步包装器都在核心包中。需要手写 CUDA 后端或配置内部多进程池时，在同一环境安装 `python -m pip install ./core ./extras`。

部署时复制 `core/white_line/` 至应用的 Python 包目录，或在本仓库根执行 `python -m pip install .`。假如复制到 `main_app/white_line/`，下例的导入前缀改为 `main_app.white_line`。应用进程与派生工作进程使用同一个包名。完整目录边界见 [代码库结构](REPOSITORY_STRUCTURE.md)。

上游每场重新拟合场地后，可以用新坐标投影本场父线和子段，每帧传入 `parent_priors` 和 `priors`。若由本模块负责投影，把拟合后的地面坐标作为 `parent_segments_world` 和 `segments_world` 传入构造器，使用已标定的 `process()` 入口。[场次参数与世界坐标示例](FULL_LINE_LSD.md#数据与几何约定)

```python
from white_line.full_line import FullLineSegmenter
from white_line.synchronous_ordering import SynchronousOrderedSegmenter

core = FullLineSegmenter(estimate_motion=False)
processor = SynchronousOrderedSegmenter(
    core,
    processing_mode="ordered",
    first_input_seq=0,
    max_reorder=3,
    max_in_flight=5,
)
```

同一个镜头流复用同一个 `processor`，允许多个外部线程同时进入。每次调用同步阻塞，直接返回本帧 `ProtectedFrameResult`；没有对外 Future、回调或后台取结果接口。全部直播请求经包装器进入，不与 `core.process*()` 旁路混用。多场比赛、并行摄像机流应使用独立实例和历史。

外部投影入口的完整调用形式为：

```python
result = processor.process_projected(
    frame_bgr, frame_id, timestamp_ms,
    input_seq=None,
    shot_seq=None,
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

前三个参数可按位置传入，其余均为关键字参数。`priors` 必须提供；其余默认值见表。该入口在代码中标记为 `image_diagnostic`，含义是只接收像素几何、不宣称完成了物理测宽；它使用与相机入口共享的观察、拟合和保护路径，可以作为原系统已经完成投影时的业务入口。

### 输入合同

| 参数 | 数据与约束 |
|---|---|
| `frame_bgr` | NumPy `uint8`、`(H,W,3)`、BGR 原始帧；不要求固定为 1080p。输入的是合成广告之前的画面。 |
| `frame_id` | 整数，表示源视频帧身份；主镜头中断调用后可以跳号。 |
| `timestamp_ms` | 非负有限数，源视频毫秒时间戳，不使用前置线程到达时刻。有序模式中，同镜头的帧编号和时间戳严格递增。 |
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

图像、端点、线宽、遮挡 mask 和运动矩阵必须属于同一帧、同一图像坐标系。图像和标定应已完成一致的畸变处理；模块拟合直线，不处理未去除的镜头畸变曲线。如果外部改变了图像尺寸或进行了裁剪/缩放，必须同步变换所有端点、宽度和遮挡 mask。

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
- 父线决定从哪里获得位置和方向证据；子段决定在哪里生成保护。父线未要求保护的部分不会自动加入广告保护。子段离屏但父线可见时，有序模式仍可能更新父线历史。

目前业务层固定支持三个 ID：

| ID | 对应物理直线及默认业务子段 |
|---|---|
| `center_midline` | 整条中场线；保护中圈内子段 |
| `left_penalty_front` | 左禁区前沿直线；保护弧顶下规定子段 |
| `right_penalty_front` | 右禁区前沿直线；保护弧顶下规定子段 |

字典可只包含其中一条、两条或三条线。缺失 ID 返回不可用目标，不传虚构的零长度线。未知 ID 会报错。不要把底线临时放进 `center_midline` 槽位：有序历史与物理身份会混淆。通用低层 `observe_full_line()` 可观察任意方向直线，但新增业务目标需要另外扩展固定 ID、状态及输出容量，本文示例不实现该扩展。

`parent_priors=None` 与 `parent_priors={}` 不等价：前者复用 `priors` 作为父线，后者明确表示没有父线。如果 `priors` 中有子段而显式父线字典缺少其同 ID 父线，接口会报错，不会自动补回。

**此像素入口不需要 `width_profile`、相机矩阵或调用模块的测宽预热。** 即使核心已经加载了 `width_profile`，`process_projected()` 仍完全采用本次输入的 `widths`，不会用档案自动补充、替换或修正它们。外部负责按场次确定物理线宽，并计算本帧父/子段投影宽度。直播的图像观测仅修正位置和方向，不用本帧测宽覆盖输入宽度。若改用 `processor.process(..., world_to_image=H)` 或 `K/w2c` 相机入口，才需要冻结线宽档案及世界坐标线段；详情见 [FULL_LINE_LSD.md](FULL_LINE_LSD.md)。

### 当前保护和独立修正配置

`FullLineSegmenter` 当前默认 `protection_policy="strict"`、`margin_px=feather_px=end_margin_px=0`、`inside_feather_px=0`，在校正后的有限几何条带内完整保留像素，范围外 alpha 为零。输入 bbox 上下文不自动成为保护。`inside_feather_px=0.5` 是向内过渡的可选消融，细线可能没有完整保护核心，所以不默认开启。

独立模式默认 `independent_correction_px=4.0`、`independent_correction_width_ratio=2.0`，以连续置信权重和分段饱和限制整个子段足迹相对本帧投影的刚性位移；上限还受可见子段宽度两倍约束。实际校正量在上限 75% 内不做额外几何缩小，超出后才使用连续 tanh 尾部，避免把准确观察强拉回抖动投影。0 表示纯投影输出，`None` 恢复旧独立单帧修正。有序模式保留既有运动对齐 EMA/adaptive 的位置逻辑，但默认栅格同样是 strict。无历史的有限修正不能消除上游投影抖动或保证邻帧速度。

这些参数在核心构造时设置，不能通过包装器逐帧修改；兼容旧 expanded 默认需显式恢复三项旧边距和旧独立修正。旧独立 `protection_alpha()` 与 `ProtectedWhiteLineSegmenter` 仍默认 expanded。完整定义、兼容代码和测试边界见 [STRICT_PROTECTION_BAND.md](STRICT_PROTECTION_BAND.md)。

## 2. 返回合同

返回 `ProtectedFrameResult`，不是字典或合成后图像。

| 顶层字段 | 内容 |
|---|---|
| `frame_id`, `timestamp_ms`, `scene_id` | 输入帧身份，用于和广告、原图、输出帧匹配。 |
| `frame_shape` | 原始帧形状 `(H,W,3)`。 |
| `regions` | 固定三个目标的 `ProtectedRegionResult` 列表，包含不可用目标。通过 `region_id` 查找，不假设只有可见目标。 |
| `timings_ms` | 核心完整调用及各阶段耗时，包含观察资源等待；进程模式还有输入复制、帧资源等待等。嵌套计时不能重复相加。 |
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

`status="protected"` 不等于本帧 LSD 成功；无可靠观察也可使用投影或历史回退。检查 `result.diagnostics["parents"][region_id]` 中的 `observation_used`、`history_used` 和观察诊断，不用 status 当检测置信度。

输入为借用：从开始等待到同步调用返回，调用方不得修改或复用上述输入缓冲。返回结果中的 alpha 为调用方独立持有，后续调用、切换模式、关闭不会改写已返回数组。可调用 `result.compose_protection_alpha()` 分配并合并一张原图大小的 float32 白线保护图；生产渲染器直接消费 ROI 时可省去这张全图中间数组。

## 3. 多线程同步调用与模式切换

| 行为 | `ordered` | `independent` |
|---|---|---|
| 外部线程 | 多线程同步进入，各自等待并返回自己的帧 | 相同 |
| 顺序 | 按连续 `input_seq` 恢复源顺序，核心逐帧执行 | 不等待源顺序，不读写时序历史 |
| 平滑 | 有有效运动时先对齐历史，再融合位置/方向 | 连续置信加权的本帧有限修正，默认最多 4px 并受可见子段宽度两倍限制，小修正保留原幅 |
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

本次交付的[验证记录](../outputs/projected_endpoints_integration_release/validation.json)核对示例源码 SHA、72 次同步调用和两模式切换；两条运行路径的 36 帧几何/状态及 36 对审阅 PNG 均完全一致。完整普通回归与原生预加载回归各通过 612 项，其中包含新增的 5 项接入测试；日志分别为[普通回归](../outputs/projected_endpoints_python_tests.txt)、[原生回归](../outputs/projected_endpoints_native_tests.txt)。检测核心和冻结基线未修改；这里没有重测原系统 GPU 渲染。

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

该配置是当前机器的显式独立模式推荐，不是构造默认值，也不是每帧小于 10ms 的承诺；有序模式的排序等待另计。迁入原系统后，在目标 CPU、并发规模、可见线长、输入缓冲及 GPU 合成负载下复测，见 [观察进程比较](OBSERVER_WORKER_COMPARISON.md) 和 [性能配置](TILE_GROUPS.md)。

示例同时预启动两套模式资源，以展示切换时无需临时启动；有序观察进程与独立帧进程中的观察资源会同时驻留，资源占用高于只使用独立模式的配置。生产按预算决定是否同时预启动；若采用按需启动，首次创建资源的耗时必须计入实际延迟。

## 6. 生命周期与失败处理

- 停机/替换实例前停止新提交，收齐在途结果，再 `processor.close()`；默认连同核心资源一起关闭。关闭后不可通过模式切换复活。
- 有序模式重复序号、超出乱序约定、错误运动参考均明确报错，不静默跳帧。核心调用失败不推进该序号；业务应处理原因并重试同一任务，而不是让后帧绕过。
- 可以配置 `wait_timeout_s` 监测缺失前序任务。等待超时会中止该包装器流并唤醒等待调用，不是丢弃超时帧继续。恢复需要明确修复任务/重建入口及序号水位；不要把异常吞掉后假装完整处理成功。
- 独立模式没有源顺序等待，但仍受常驻帧槽位和观察资源约束。外部限制线程数和在途缓冲，不把无限堆积当吞吐扩展。
- 保留 `frame_id` 映射、原图与广告素材直到本帧合成结束；检测结果返回顺序不等于源视频输出顺序。

验收应同时检查全部帧都有结果、输入不被修改、ROI 与原图对齐、宽度未被图像测宽覆盖、镜头历史不串流、人物完整保护、缺漆草地槽及线外多保护。检测耗时、排序等待、内部资源等待和广告合成耗时分别报告，完整调用延迟保留全部等待。
