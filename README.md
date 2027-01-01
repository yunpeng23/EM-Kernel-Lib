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

## 基础场、频域与单元计算

从库根运行 `python -m examples.basic_chain`。归一化一维横波沿 z 传播，三维数组保留横向均匀维度。96 步测试包含预计算吸收系数、软源、偶数点接收阵列和单频累积。另用周期平面波核对 Helmholtz 作用，验证单位四面体的对称性与常量零空间。未验证工程反射率。

各入口使用 `get_operator(name, 'cuda')` 或 `get_operator(name, 'numpy')`，仅接受同精度同设备 C 连续 FP32/FP64 数组。三维标量为 (nx,ny,nz)，向量在前面增加分量轴。复数使用实部、虚部两个平面。有限性、正材料及系数物理范围由调用者保证。FEM 梯度为 (4,3,M)，体积与系数为 (M,)，局部输出为 (4,4,M)。

| 注册名 | 位置参数 | 方程及范围 |
|---|---|---|
| `fdtd.yee_electric_flux_divergence_3d` | `e, epsilon, spacing` | ρ=Σ D⁻ₐ(εₐEₐ)，当前边减前边，周期。边到节点，ε 与 E 同位置。 |
| `fdtd.yee_pec_boundary_3d` | `field, faces=63` | PEC 投影。按 x−、x+、y−、y+、z−、z+ 六位选择首末存储面，清零切向 E，返回独立副本。调用方负责 Yee 半格对齐。 |
| `fdtd.yee_pmc_boundary_3d` | `field, faces=63` | PMC 投影。按 x−、x+、y−、y+、z−、z+ 六位选择首末存储面，清零切向 H，返回独立副本。调用方负责 Yee 半格对齐。 |
| `fdtd.yee_cpml_electric_update_3d` | `e,h,psi_e,epsilon,sigma,a_e,b_e,kappa_e,spacing,dt` | CPML E 步，周期索引，前三平面输出场，后六平面输出带符号导数记忆。 |
| `fdtd.yee_cpml_magnetic_update_3d` | `h,e,psi_h,mu,a_h,b_h,kappa_h,spacing,dt` | CPML H 步，周期索引，前三平面输出场，后六平面输出带符号导数记忆。 |
| `fdtd.yee_material_coefficient_3d` | `epsilon,sigma,dt` | 梯形导电更新系数，Ca 在前，Cb 在后 |
| `fdtd.yee_material_interpolation_3d` | `material` | 单元中心至各电边的四点周期平均 |
| `fdtd.electric_dipole_source_3d` | `e,j,epsilon,dt` | 预采样偶极源对 E 的局部软注入。 |
| `fdtd.magnetic_dipole_source_3d` | `h,m,mu,dt` | 预采样偶极源对 H 的局部软注入。 |
| `fdtd.yee_gradient_3d` | `phi, spacing` | Gₐ=(φ(q+eₐ)−φ(q))/Δa，周期。节点到边，可与前向旋度级联。 |
| `fdtd.yee_poynting_vector_3d` | `e, h` | S=E×H，E 边沿两个横向正邻平均四点，H 面沿法向正邻平均两点，周期。输入须时间同步，输出在体心。 |
| `fdtd.yee_energy_density_3d` | `e, h, epsilon, mu` | w=Σ[εₐ Eₐ²+μₐ Hₐ²]/2，各分量已采样，按单元索引汇总，不再插值。同一时刻的非色散材料，求和乘体积可得周期总能量。 |
| `fdtd.fdtd_cpml_update_3d` | `g, psi, a, b, kappa` | ψ′=bψ+ag，修正导数 g′=g/κ+ψ′。输入 g 为单轴离散导数，返回两个平面 ψ′、g′。调用方提供预计算系数，κ≥1，0≤b≤1。不构造边界层。 |
| `fdtd.fdtd_source_injection_3d` | `field, source, scale` | out=field+scale·source，同位置软源叠加。注入到单个场分量，不提供硬源覆盖。 |
| `fdtd.fdtd_probe_sampling_3d` | `field` | out(i,j,k)=field(i,j,2k)，固定 z 偶数点规则接收阵列，奇数长度保留末点。单分量规则采样，不做散点插值。 |
| `fdtd.fdtd_dft_accumulation_3d` | `acc, sample, phase` | A′=A+sample·exp(−i phase)，单频无归一化，实虚两平面。调用方逐步给出角频率乘时间，累积结果可再次输入。 |
| `fdfd.fdfd_helmholtz_3d` | `u, epsilon, sigma, spacing, omega, mu` | L(u)=−Δₕu−ω²μεu+iωμσu，周期七点，正时间指数，恒定 μ，实虚两平面。不求逆，不提供吸收边界或向量耦合。 |
| `fem.fem_tetrahedral_element_matrix` | `grad, volume, coefficient` | Kᵉᵢⱼ=coefficient·volume·∇Nᵢ·∇Nⱼ，输入物理坐标 P1 形函数梯度、正体积及标量系数，输出每元 4×4 刚度。不组装全局矩阵，不含矢量边元。 |

### 运行时约定

这十个入口的注册模块按包和算子名缓存，缓存不保存设备数组。若修改注册文件，请在新进程中加载。显式指定 `implementation="cuda_b256"` 可使用开发版的 CUDA 核和启动形状。优化基准另行冻结，包含原始 Python 调用路径。小网格尤其容易受主机提交延迟影响。

## 离线交互回放

从源码库根目录生成一个新文件。默认用 CUDA 推进，并逐帧核对 NumPy 数据。仅使用 CPU 时显式加 `--backend numpy`。为防止丢失旧结果，输出路径必须尚不存在。

```bash
python -m examples.visualize --output ~/em-fields.html
```

浏览器直接打开 HTML，无需启动服务器。脉冲页上图显示当前 Ex 剖面，下图按时间向下排列。点击时空图选时间和最近的偶数 z 接收点，右侧显示波形及当前单频 DFT 累积幅值。三维页保存全部 Ez 网格点，切换 XY、XZ、YZ 面后点击切片选择探针。色标按各自全程峰值固定，关闭弱场增强后为线性映射。

帧号从 1 开始，显示更新后的电场。单频相位沿用 basic_chain 的零基步号。数据为归一化单位，采集会触发设备到主机传输，不用于性能测试。

## 交互式仿真

从算子库根目录执行以下命令，然后打开 [本机仿真实验台](http://127.0.0.1:8765/)。

```bash
python -m examples.live
```

服务只监听本机，默认使用 CUDA。纯 CPU 模式请显式加 `--backend numpy`。保持终端打开，按 Ctrl+C 退出。一个进程只维护一组场，刷新页面或另开标签页会重置该组场。运行性能实验前先关闭服务。

- **单步**发送一次计算请求。**开始计算**连续请求新场，暂停后允许已经提交的一步完成。速率选项限制页面请求频率，不改变稳定时间步长。
- **追加脉冲**在当前场上追加一次软源或外加电流，暂停时也会推进一步。更换模式或修改参数会重新初始化场。空间切片和探针只影响显示。
- 脉冲模式保留 CPML 记忆和全部时间步的 DFT 累积。三维模式保留交错的电磁场，每步与独立旋度及磁通散度核对。两种模式都只保留最近 192 帧用于绘图，物理状态持续推进。此界面包含同步和传输开销，不用于吞吐测量。
