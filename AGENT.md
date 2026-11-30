# Coding agent 接回原系统的工作说明

## 任务与阅读顺序

本仓库提供足球白线保护子模块。每个主镜头帧提交三组父线和目标子段，由模块判断入画并同步返回子段保护 alpha。主系统可提供本帧 BGR 原图、相机标定与场地几何，调用 `process()`，也可把三组完整像素端点与两端线宽交给 `process_projected()`。原 VirtualAds 渲染器将保护与完整前景取 max 后合成广告。相机参数估计、视频解码/编码和广告版位投影由原系统负责。

**部署目录是 `core/`。** 可以在其中独立执行 `python -m pip install .`，或直接把 `core/white_line/` 复制到应用命名空间。默认核心提供 OpenCV 与原生 PyTorch 定位、同步有序和独立模式。PyTorch 路径要求目标机已安装 CUDA 版 PyTorch。只有使用旧手写 CUDA、C 后端或多进程池时才额外安装 `extras/`。详见[独立部署示例](core/README.md)。

当前 `FullLineSegmenter` 默认 strict：外边距/外羽化/端点延长为零，几何内 alpha=1；独立模式只做以本帧投影为锚的有限校正，默认上限同时受 4px 和可见子段宽度两倍限制，小修正保留原幅，上限附近使用连续饱和尾部。迁移前阅读 [严格保护与兼容参数](docs/STRICT_PROTECTION_BAND.md)，不要从旧性能报告推断当前默认策略。

## 当前 VirtualAds 接入配置

1. 以仓库根 README 的像素端点示例作为独立逐帧入口。开启 `torch_parallel`、`evidence`、`retry_rejected_targets`、`retry_blurred_targets`、`observer_options["merge_target_reviews"]`，使用 `diagnostics_level="minimal"`。在输出进程内对指定 GPU 预热，同流复用实例；主系统对应开关 `config.white_line_merge_target_reviews` 默认关闭，需显式开启。
2. 适配 `shared_line_world_coords_3D` 时按本场快照取父子几何。带畸变时保留原图，把端点和边界正向投影，按子段确定一根直线。像素核心的第三个参数 `timestamp_ms` 必填，独立模式可以传 `0.0`。场地表索引、近景宽度和两种投影入口的分工见[主系统适配](docs/PROJECTED_ENDPOINTS_INTEGRATION.md#virtualads-adapter)。
3. 在部署环境运行[核心 README 的两帧示例](core/README.md)，验证三个 ID、入画数、ROI 形状与渲染输入。再用[多线程示例](examples/projected_endpoints_demo.py)检查乱序、切镜和模式切换。实测报告区分含栅格化的完整同步返回及仅扣除栅格化的耗时。[104 张预热帧](docs/TORCH_PARALLEL_LINE.md#live-104)

迁移 `PipeOutProcess` 时对照 [可运行输出子进程](examples/pipe_out_process_demo.py) 和 [逐方法合入说明](docs/PROJECTED_ENDPOINTS_INTEGRATION.md#运行完整输出子进程示例)。示例默认开启合批；实际主系统保留自己的传输协议和输出缓冲。

## 进一步阅读

1. [外部投影接口与完整接入合同](docs/PROJECTED_ENDPOINTS_INTEGRATION.md)。
2. [完整可运行示例](examples/projected_endpoints_demo.py)。
3. [两种模式与生命周期](docs/PROCESSING_MODES.md)、[同步重排约定](docs/SYNCHRONOUS_ORDERING.md)。
4. 阅读 [严格保护与独立校正](docs/STRICT_PROTECTION_BAND.md)；按需读 [代码结构](docs/REPOSITORY_STRUCTURE.md)、[目录迁移](docs/CODE_LAYOUT_MIGRATION.md)、[性能配置](docs/TILE_GROUPS.md)、[观察进程比较](docs/OBSERVER_WORKER_COMPARISON.md)。历史报告不是当前机器的实时保证。
5. 使用 NVIDIA 并行定位时，参见 [GPU 定位接口与四路回放](docs/CUDA_PARALLEL_LINE.md)。默认 CPU 观察通过 `lsd_backend="opencv"` 选择。
6. 使用 PyTorch 内置算子定位时，参见 [PyTorch 定位、预热与五路对照](docs/TORCH_PARALLEL_LINE.md)。

`AGENT.md` 是本项目约定的交接文件，并非所有 coding agent 都会自动发现的文件名。给 agent 的任务提示应明确包含“请先阅读白线子项目根目录的 AGENT.md 和其中的接入文档”；如项目另有 `AGENTS.md` 自动入口，按其链接阅读本文件。本文没有额外权限确认步骤。

## 代码位置

| 路径 | 作用 |
|---|---|
| `core/white_line/full_line.py` | `FullLineSegmenter`，处理父线观察、子段修正、时序跟踪和保护栅格化。 |
| `core/white_line/synchronous_ordering.py` | `SynchronousOrderedSegmenter`，支持多线程同步调用、乱序重排和空闲切换模式。 |
| `core/white_line/block_lsd.py` | 分块 LSD、证据采样与稳健加权 SVD。 |
| `core/white_line/protection_core.py` | `ProtectedFrameResult` / `ProtectedRegionResult`、保护 alpha 和直接像素先验解析。 |
| `core/white_line/protection_compositing.py` | `attach_protection`、`render_with_protection`、CPU 参考合成和 renderer 工厂。 |
| `extras/white_line/parallel_observation.py` / `independent_process.py` | 可选的观察进程和帧级进程池。外部多线程同步调用仅依赖核心。 |
| `examples/projected_endpoints_demo.py` | 外部端点到保护合成的完整业务示例；只在源码 checkout 使用。 |
| `experiments/` | 评测、数据适配、场景生成实现，不是运行依赖，不进入部署 wheel。 |
| `scripts/integration/` | 既有真实 renderer 检查。工具脚本不作为业务核心导入路径。 |
| `tests/{detection,geometry,concurrency,integration,evaluation,compatibility}/` | 按功能分类的回归；统一从根目录 discover。 |
| `white_line/baselines/`、`white_line/legacy/`、已发布 `outputs/` | 冻结基线和历史证据，不改写。 |

## 迁移步骤

1. **核对原系统链路**：找到当前原始帧入口、外部相机投影、主镜头判定、前置线程池、广告渲染、前景 mask、最终帧顺序管理的位置。读原系统自己的说明和调用点，不以本示例替换其真实相机/Gaussian 回调。
2. **安装或复制核心包**。在本仓库根执行 `python -m pip install ./core`，或把 `core/white_line/` 整体复制进主系统。依赖为 Python >=3.10、NumPy 和 OpenCV，版本范围见 `pyproject.toml`。复制后通过主系统包路径导入。同一进程统一使用一个导入路径，特别是 Windows `spawn` 的主进程与工作进程。旧检测器、`profile`/`hybrid` 观察和冻结版本仅供完整源码环境复现；运行旧测试用 `python -m pip install -e ".[legacy-integration]"`。
3. **建立外部投影适配**：输出 `priors`（业务子段）和 `parent_priors`（观察父线），同一帧、同一原图坐标系；端点二维、线宽为完整像素宽度；外部从本场固定物理线宽计算投影。使用 `process_projected()`，不伪造相机矩阵，也不强制本模块预热或 `width_profile`；即使核心已加载档案，该入口仍只使用本次输入的像素宽度。
4. **建立长生命周期入口**：每个独立流一个核心和同步包装器。核心默认保持 `processing_mode="ordered"`，由包装器选择两种模式以支持后续切回。全部请求走包装器；输入借用至同步返回，输出再与本帧广告匹配。
5. **接入乱序与运动元数据**：主镜头任务在前置并行之前分配连续 `input_seq`。有序模式传 `input_seq/shot_seq`；传运动时标明上一成功任务 `motion_from_input_seq`。保证缺失前序任务有线程可运行，不能让晚帧占满前置线程池后阻塞等尚未调度的早帧。
6. **接入合成**：读取每个区域的 `bbox/protection_alpha`，用已有 `mask_coor_list` 机制或共享合成 helper；与完整前景 alpha 按 max 合并。保证每个结果作用于它自己的原图、广告和时间戳。GPU renderer 按其线程安全约定串行复用，并遵守原系统源帧顺序及相机/模糊历史更新要求。检测可多线程、乱序不代表 renderer 可并发或乱序；仅加串行锁不自动恢复源顺序。
7. **接入模式控制与停机**：业务停止新提交、收齐所有在途调用后，调用 `set_processing_mode()`。切回 ordered 必须传 `first_input_seq`。关闭前同样收齐请求，再 `close()`。普通构造参数变更需重建，不能热改共享进程属性。
8. **完成验证再报告**：先跑便携示例/集成测试，再在原系统真实样本做端到端核验。报告修改调用点、数据契约、模式、测量边界和局限，不把合成样本的成功当作真实直播已验证。

## 必须保留的行为

- 对外是阻塞同步方法，不新增异步 API、Future 返回或必须轮询取结果的队列。示例的外部线程池只是模拟原系统调用方。
- 每一帧都处理；ordered 恢复顺序后逐帧提交，independent 可乱序并发但不读写时序历史。不能以丢掉迟到帧达到速度目标。
- 固定 ID 为 `center_midline`、`left_penalty_front`、`right_penalty_front`。调用方可始终提交三组完整几何，模块按有限子段的投影条带裁剪。像素入口也接受稀疏字典。两种入口均返回三个身份槽，完全离屏的子段返回 `status="out_of_frame"` 和空 ROI。
- 父/子段共线且子段包含于父线。保留完整端点，画外部分由模块裁剪；不要把观察父线范围全部加入广告保护。`parent_priors=None` 复用子段作父线，显式 `{}` 表示无父线；子段存在而显式父线字典缺少该 ID 会报错。
- 上游每场重拟合后，像素端点入口应使用本场投影结果。世界坐标入口可在 `FullLineSegmenter` 构造时传 `parent_segments_world` 和 `segments_world`，供该场预热和直播共用。两组地面端点必须与相机标定使用同一坐标系和单位。[世界坐标接入示例](docs/FULL_LINE_LSD.md#数据与几何约定)
- 输入原图为 BGR `uint8 H×W×3`，端点为全图坐标。`widths` 两端完整宽度为 `(0,64]` 像素。保持带畸变原图时，传入其原始坐标系的正向投影。若上游裁剪或缩放，所有几何及遮挡须同步转换。
- `process_projected()` 不测量真实世界线宽，不自动稳定外部相机尺度；最终宽度保持当前外部子段投影值。相机缩放抖动可能传入宽度。
- `protection_alpha` 是 ROI 局部 float32 `[0,1]`，1 保留当前原视频，0 允许广告。它不是白漆概率，不涂白、不修复缺漆。缺漆处保留草地，草地槽仍需验收。
- `FullLineSegmenter` 默认 `protection_policy="strict"`、三项外扩参数为 0、`inside_feather_px=0`，几何内完整保留、外部为零；向内 AA 非默认，细线可能侵漆。strict 相对校正后几何，不保证相对真实漆边无误差。旧独立函数/`ProtectedWhiteLineSegmenter` 仍默认 expanded，不能统一改写所有默认值。
- 主系统的单帧接入设置 `independent_correction_mode="evidence"`。Torch 路径启用 `retry_rejected_targets=True` 和 `retry_blurred_targets=True`。父线失败或目标一端缺少支持时复核对应子段。有效父线只有在局部拟合同时支持两端、并确认端部偏离时才被替换。对于被画边截断的弱线，跨越大部分可见段且两端一致的证据可以仅修正法向位置。输出使用原始子段长度和两端投影宽度。设置 `config.white_line_retry_blurred_targets=False` 可恢复常规子段复核，设置 `config.white_line_retry_rejected_targets=False` 可恢复仅用父线的版本。[验收规则](core/README.md)
- 库的独立模式默认 `independent_correction_mode="bounded"`。该策略按置信度缩放刚性校正量，并用 `independent_correction_px=4`、`independent_correction_width_ratio=2` 限制位移。仅在该策略中，0 表示纯投影，`None` 表示旧独立修正。
- 主入口 `visible_mask=None`，旧可见性基线保持可用但不能乘回保护图造成孔洞。不要将 `raw_protection_alpha` 与修正 alpha 合并；raw 是对照。
- `status="protected"` 包含回退得到的条带；查父线 diagnostics 的 `observation_used/history_used`，无观测可以回退投影/历史。低标定质量可能输出全零 alpha。
- 遮挡观察 mask 的非零像素用于排除定位证据；最终合成仍需完整人物保护。0/255 观察 mask 转成 `[0,1]` 后才可用于合成。不同保护取 max，renderer `mask_radius=0`，不得为 strict 条带再次增加外羽化；可选向内过渡也不重复处理。`make_protection_renderer()` 会内部设定该值，调用 helper 不得再传 `mask_radius`（显式 0 也拒绝）。
- 每帧使用本帧原始 `data_dict` 调一次 `attach_protection()`，不递归积累上帧返回的 `mask_coor_list`。新接入可从第一次调用就启用 `reject_repeated=True`（`render_with_protection` 也接受），拒绝重用已标记返回字典；该检查不识别未标记旧缓存，不做颜色阈值。
- 有序同镜头帧编号/源时间戳递增，`input_seq` 只覆盖会提交的主镜头任务。切镜、返回主镜头或物理目标身份变化时明确重置。像素入口不自动识别替换同 ID 的业务语义。
- `estimate_motion=False` 且未提供 `motion_h` 时，不宣称已有运动对齐平滑。像素入口没有相机 H 可推运动；示例运动来自外部已知数据，原系统需提供真实运动或显式开启图像运动估计。
- 核心、内部资源、包装器关闭/超时异常不可吞掉后继续冒充完整处理。等待超时会中止该流，不会静默跳帧。失败帧应按错误原因重试或由业务显式重建流和水位。

## 运行与验收

从本仓库根执行：

```text
python -m pip install -e ".[legacy-integration]"
python examples/projected_endpoints_demo.py --help
python examples/projected_endpoints_demo.py --output outputs/projected_endpoints_demo
python -m unittest discover -s tests -t . -p test_projected_endpoints_demo.py -v
python -m unittest discover -s tests -t . -v
```

默认示例每阶段 12 帧、共 36 帧，覆盖有序→独立→有序切换、四线程批内逆序、单/双/三线和切镜。外部帧包/同步调用/参考合成分别在 `ExternalProjectedFrame`、`process_external_frame()`、`composite_external_ad()`；`create_processor()` 负责初始化和显式资源预启动。查看新输出目录下 `report.json`、`index.html` 与 `reviews/`，既有输出目录不会被覆盖。可通过 `--frames-per-phase`、`--width`、`--height` 调整示例规模。示例只依赖基本检测包及 OpenCV 写 PNG，不要求 Pillow、GPU 或真实比赛视频。

此前接入合同演示的历史证据（不是本次 strict 对照）：[便携版查看页](outputs/projected_endpoints_integration_release/python/index.html)、[便携版报告](outputs/projected_endpoints_integration_release/python/report.json)、[native-process 报告](outputs/projected_endpoints_integration_release/native/report.json)。这些运行各 36 帧，使用 CPU 参考合成；GPU 接入片段仅核对已有父项目源码接口，本次没有重测 GPU。

部署机有兼容 C 编译器时，可验证原生路径：

```text
python scripts/development/build_native_lsd.py
python examples/projected_endpoints_demo.py --runtime native-process --output outputs/projected_endpoints_demo_native
python scripts/development/run_native_tests.py
```

Windows 进程创建置于 `if __name__ == "__main__":` 内。更新 strict C 栅格源码后显式重建并检查 `strict_raster_available`；显式 native 缺能力报错，auto 使用 Python strict 回退，不改成 expanded。不要在生产直播调用中编译；不要把当前 CPU 专用构建直接复制到其他 CPU。原生测试用真实脚本入口，不能用 `python -` 启动 Windows multiprocessing。建议的 4 帧工作进程、3 观察进程、auto 分组、minimal 诊断和 native 后端是显式性能配置，不是构造默认值；见接入文档。不要无授权修改调用方 GC、全局 OpenCV/BLAS、CPU 亲和性或系统电源配置。

融合后的最小验收结果应能回答：

1. 单线、双线、三线、部分离屏、完全离屏及遮挡输入是否均有正确的逐帧结果；ROI 右/下界是否正确使用 exclusive 语义？
2. 三帧以内乱序的有序调用是否零丢帧，独立模式是否不借用历史；切换是否只发生在空闲边界，返回 ordered 的第一帧是否重置旧位置？
3. 输入缓冲是否直到调用返回都未复用；已返回 alpha 在后续调用/关闭后是否保持不变；结果是否始终按源帧身份合成？
4. 父线外部证据是否参与拟合，而保护只覆盖规定子段；输出几何宽度是否仍为输入子段宽度？
5. 广告侵入白漆、缺漆草地槽、线外额外保护、人物被广告覆盖、重复羽化是否分别检查？
6. 检测核心、排序等待、内部资源等待、输入复制及广告合成是否分开计时，同时保留完整调用延迟；是否记录 P95/P99/最大值和慢帧，而非仅平均值？

已有 i9-14900KF 测量不能直接保证目标原系统每帧 <10ms；不得把公开合成/派生连续帧描述成已验证真实连续直播。集成工作默认不改算法、不重写已发布基线和历史数据。若实测暴露算法问题，先保存当前对照，再单独说明改动及效果/耗时。

## 可以直接交给 agent 的提示词

> 请先阅读白线子项目根 AGENT.md、docs/PROJECTED_ENDPOINTS_INTEGRATION.md 和 examples/projected_endpoints_demo.py，并遵守原系统现有工程约定。把白线模块接入主镜头链路，外部提供父线/规定子段投影端点及完整像素线宽，使用 process_projected()。保留多线程阻塞同步调用和 ordered/independent 空闲切换，每帧有结果；在原渲染器中将 ROI protection_alpha 与完整前景取 max，关闭重复羽化。相机估计由原系统负责，不把示例生成器接到生产。先核对数据坐标、线程调度和帧身份，再实施适配、测试和效果验证；报告实际修改点及耗时边界，不改冻结基线，不宣称未经测量的实时保证。
