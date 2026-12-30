# EM-Kernel-Lib 独立电磁算子库

单独安装时，在已激活的 Python 环境中执行以下命令。

```bash
git clone https://github.com/yunpeng23/EM-Kernel-Lib.git
cd EM-Kernel-Lib
python -m pip install .
python -m unittest emkernels.test.fdfd.test_scalar_transverse_electric_2d
python -m unittest emkernels.test.fdtd.test_yee_electric_field_update_3d
```

NumPy 可运行 CPU 版本。使用 NVIDIA GPU 时安装与 CUDA 版本匹配的 CuPy，例如 CUDA 12 环境可用 `python -m pip install '.[cuda12]'`。

已注册周期三维 Yee 电场、磁场、含外加电流的电场更新、磁通密度散度、前向和后向旋度，以及二维标量横电和横磁算子。通过 list_operators() 查询完整名称。

| 框架根目录下的路径 | 职责 |
| --- | --- |
| registry/__init__.py | 按目录枚举名称，按名称加载注册模块，解析后端与实现 |
| registry/fdfd/scalar_transverse_electric_2d.py | 该算子的调用函数、实现名称、默认值、block 参数 |
| ops/fdfd/ | Python 接口、输入检查、CuPy RawKernel 加载与调用 |
| include/fdfd/ | .cuh 设备端类型与辅助定义，C++ 接口按需增加 .h |
| src/fdfd/ | .cu 核函数实现 |
| test/fdfd/ | 每个 test_算子名.py 内定义 cpu_reference 与正确性测试 |
| benchmark/fdfd/ | 单版本计时，独立运行时输出到终端 |

## 调用

可在源码根目录直接导入 `emkernels`，也可在安装后从其他目录导入。直接调用按输入数组类型选择后端，注册接口可以明确指定后端。CUDA 默认使用每块 256 线程的融合核，NumPy 默认使用 array_roll。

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

在算子仓库根目录执行以下命令。默认规格为 512×512、2048×2048、4096×4096，首次运行会先逐点核对独立 CPU 参考。可重复传入 `--shape` 指定其他规格。

```bash
python benchmark/fdfd/bench_scalar_transverse_electric_2d.py --backend numpy --shape 17 23
python benchmark/fdfd/bench_scalar_transverse_electric_2d.py --backend cuda
```

独立运行输出每次调用的中位耗时（微秒），包括分配和调用，不计输入传输、参考验证和首次编译。作为 Agent 子模块时，入口复用工作区的计时、验证和归档工具。CUDA 不可用时直接报错。

三维 Yee 电场更新默认 CUDA 实现为 `cuda_opt20`，采用 32×4 线程块及每线程计算三个电场分量。显式坐标覆盖三轴周期前驱，超出二维/三维 grid 限制时使用线性三分量融合。可通过 `implementation="cuda_b256"` 显式选择首版实现。NumPy 接口与物理契约保持一致。

## 周期 FDTD 示例

从库根目录执行 `python -m examples.yee_loop`，需要 NumPy、CuPy 和 CUDA。32 步点电流激励穿过介质界面，每步用独立旋度复核场更新和磁通散度，最后对比 CPU 与 GPU 探针。示例含同步检查，不用于性能测量。
