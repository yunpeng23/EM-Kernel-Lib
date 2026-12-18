# EM-Kernel-Lib 独立电磁算子库

新增算子见[单算子入库规范](../../docs/OPERATOR_INTEGRATION.md)。

采用数值方法和算子全名作为标识。当前实现为 `fdfd.scalar_transverse_electric_2d`，对应频域二维标量横电算子。新算子可按 fdtd、fem 或 linalg 等分类扩展。

| 框架根目录下的路径 | 职责 |
| --- | --- |
| registry/__init__.py | 按目录枚举名称，按名称加载注册模块，解析后端与实现 |
| registry/fdfd/scalar_transverse_electric_2d.py | 该算子的调用函数、实现名称、默认值、block 参数 |
| ops/fdfd/ | Python 接口、输入检查、CuPy RawKernel 加载与调用 |
| include/fdfd/ | .cuh 设备端类型与辅助定义，C++ 接口按需增加 .h |
| src/fdfd/ | .cu 核函数实现 |
| test/fdfd/ | 每个 test_算子名.py 内定义 cpu_reference 与正确性测试 |
| benchmark/fdfd/ | 调用仓库公共计时工具，加载当前框架副本 |

框架还保留 CLI 已有的 CSR 和 Yee 兼容实现，分别位于 linalg 和 fdtd 分类。它们通过 `registry/candidates.py` 接入原有执行器，尚未作为新的全名接口发布。

## 调用

在仓库根目录使用 `PYTHONPATH=frameworks/EM-Kernel-Lib python` 或安装根项目后导入 emkernels。直接调用按输入数组类型选择后端，注册接口可以明确指定后端。当前 CUDA 默认 block 256 为启动参数，性能待验证。性能基线为 array_roll。

```python
import emkernels
import numpy as np

name = "fdfd.scalar_transverse_electric_2d"
print(emkernels.list_operators("fdfd"))
print(emkernels.list_implementations(name, "cuda"))
u = np.ones((9, 5), dtype=np.complex64)
args = (u, np.zeros(u.shape, np.float32), np.ones(u.shape, np.float32), (1, 1), 1, 1)
out = emkernels.fdfd.scalar_transverse_electric_2d(*args)
fn = emkernels.get_operator(name, backend="numpy", implementation="array_slices")
np.testing.assert_allclose(fn(*args), out)
```

新算子在 registry/分类/算子名.py 提供 call、defaults 和 implementations(backend)，在 ops 对应分类导出快捷调用。公共注册器自动发现文件名。Agent 的任务、工作负载和验证接入另按项目契约登记。

## 验证和测量

在仓库根目录按任务阶段执行。框架测试可用 NumPy，CUDA 验收需要目标卡和 CuPy。框架 benchmark 复用公共测量入口，实验副本使用其自身 benchmark 脚本，详见[实验工作区](../../docs/FRAMEWORK_PROJECTS.md)。

```bash
PYTHONPATH=frameworks/EM-Kernel-Lib python -m unittest emkernels.test.fdfd.test_scalar_transverse_electric_2d
python -m agent validate --operator fdfd.scalar_transverse_electric_2d --backend cuda
# 单版本开发测量，默认小、中、大三档
python frameworks/EM-Kernel-Lib/benchmark/fdfd/bench_scalar_transverse_electric_2d.py --backend cuda
```

未指定测试负载时，开发 bench 默认按小、中、大三档分别验证和计时。各算子在框架内定义适合自身的尺寸，二维标量横电算子依次为 512×512、2048×2048、4096×4096。明确指定的规格优先，不自动补齐其他档位。

框架 benchmark 通过 `tools/bench_operator.py` 调用 `agent.workflow.benchmark`，只测注册的默认实现或 `--implementation` 指定的一个实现。规格优先级为重复传入的 `--shape`、`--task` 文件的 `cases`、框架默认三档。`--profile` 仅用于独立诊断。优化任务确认后通过 `python -m agent optimize` 执行配对搜索。 使用 `--shape 257 383 --shape 512 512` 可指定两组规格。

旧 CLI 标识 te2d 可继续解析。运行记录 v2 使用 agent 与 frameworks/EM-Kernel-Lib 两份文件清单计算组合源码身份。历史 v1 记录仅包含 agent。
