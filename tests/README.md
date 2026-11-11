# 测试目录

| 目录 | 覆盖范围 |
|---|---|
| `detection/` | 分块 LSD、采样、局部证据、原生检测与稳健拟合 |
| `geometry/` | 投影、线宽、几何有效性、alpha 栅格化与位置滤波 |
| `concurrency/` | 帧进程、观察进程、分块调度、同步重排与独立模式 |
| `integration/` | 完整白线入口、广告合成、渲染输入和接入示例 |
| `evaluation/` | 数据适配、场景生成、基准、指标和报告工具 |
| `compatibility/` | 原检测接口、可见像素路径与冻结历史基线 |
| `fixtures/` | 冻结参考实现；保留原始文件字节 |

从仓库根运行完整测试，使发现器和跨测试导入使用同一个包名：

```text
python -m unittest discover -s tests -t . -v
python scripts/development/run_native_tests.py
```

只运行一个功能目录或测试模块：

```text
python -m unittest discover -s tests/concurrency -t . -v
python -m unittest tests.integration.test_projected_endpoints_demo -v
```

测试文件按功能归类，业务代码不要从 `tests` 导入。测试中的仓库根目录以
`Path(__file__).resolve().parents[2]` 定位；临时目录仍由各测试独立创建。
