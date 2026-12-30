# 数值实现定义

本文规定 DPanel 低速主线的算子装配、约束降维、非线性求解、自由尾迹收敛判据、反传内存机制与运行约束。数学模型见 [MODEL.md](MODEL.md)，接口签名见 [INTERFACE.md](INTERFACE.md)。

## 1 算子装配

| 项 | 实现要点 | 位置 |
|---|---|---|
| 双层位势核 | 源三角形 P1 偶极解析核，奇异性解析积分 | `panel/p1_lifting_g1.py` / `panel/p1_assembly_torch.py` |
| Galerkin 目标求积 | Duffy 变换张量 Gauss（默认 `galerkin_order=3`），目标面分批遍历源面 | `panel/p1_galerkin_wall.py` |
| 质量矩阵 $M$ | 逐面精确装配 $\frac{A}{12}\begin{bmatrix}2&1&1\\1&2&1\\1&1&2\end{bmatrix}$ | `panel/p1_galerkin_wall.py` |
| 约束矩阵 $J, K$ | $J$：上下岸 $\mu$ 差等于站位 $\Gamma$ hat 插值；$K$：线性速度差（初始化用） | `panel/p1_lifting_g2.py` |
| 作动盘单层源势 | 逐面精确 Wilton/Graglia 三角形单层源势弱右端项 `weak_source_rhs`（纯 PyTorch FP64）与盘速度偏置 | `panel/actuator_disk.py` |

装配满足确定性：相同网格与求积阶数产生一致的矩阵。固定壁面下自由尾迹重解只重装尾迹影响矩阵 $W$，复用缓存的 $M$ 分解、白化壁面矩阵与后缘恢复算子；固定尾迹双向作动盘 Picard 迭代（默认 `coupling_max_iter=12, coupling_relax=0.85, coupling_tol=1e-5`）与跨迎角/推力扫掠均复用已预分解的壁面算子与压力 QR，仅重算轻量的盘右端项与偏置；自由尾迹双向作动盘将入流更新直接合并进自由尾迹外循环，无需额外嵌套外循环。

## 2 约束处理与零空间降维

壁面方程与约束构成约束最小二乘：

$$\min_s \|L^{-1}(A_{\mathrm{full}} s - b)\|^2 \quad \text{s.t.} \quad C s = 0, \quad s = (\mu, \Gamma)$$

其中 $M = L L^T$ 为质量矩阵 Cholesky 分解：
1. 构造约束零空间 $N = \mathrm{null}(C, \mathrm{rcond}=10^{-11})$；若零空间为空直接抛错。
2. 白化：$B = L^{-1}[A \mid W]$，$b_w = L^{-1} b$。
3. 在零空间求解 $B N z = b_w$，回填 $s = N z$。

## 3 `pressure` 闭合求解器（默认）

外层仅对 $\Gamma$ 相关自由度做结构化 Gauss–Newton，内层预分解 $M = B N = Q R$ 并在白化坐标 $v = R w$ 下直接对 $Y = R^{-T} F^T$ 做缩放薄 SVD（高瘦时先 QR 再 SVD，即 Chan R-SVD）求解，避免显式构造 Schur 补 $S = I + Y^T Y$ 导致 $\|Y\| > 10^8$ 密网格/对称重复后缘行下双精度有效位被吞没或触发奇异矩阵错误：

- 残差：以 $L_{\mathrm{ref}} = c_{\mathrm{ref}}$ 无量纲化状态 $\hat{s} = s / c_{\mathrm{ref}}$、算子 $\hat{B} = B / c_{\mathrm{ref}}$、右端 $\hat{b}_w = b_w / c_{\mathrm{ref}}^2$ 与后缘速度图 $\hat{G}_{\mathrm{TE}} = c_{\mathrm{ref}} G_{\mathrm{TE}}$ 后构造 $r(\hat{s}) = [\hat{B}\hat{s} - \hat{b}_w;\; w \cdot p(\hat{s})]$（默认 $w = 5$），保证前向与隐式伴随在任意几何长度单位下严格不变。
- 接受判据（`pressure_kutta_acceptance`，相对量比较）：相对梯度 $\le 10^{-6}$、`wall_rms` $\le 1.05 \times$ 该算例下界、`pressure_rms` $\le 10^{-4}$。
- 失败行为：不抛异常，通过 `pressure_status`、`pressure_success`、`pressure_message` 返回诊断并保留当前解。
- 数值优势：罚项天然抑制纯展向近零模态，在复杂翼身接触和超定后缘下条件数显著优于 `potential_jump`。

## 4 `potential_jump` 闭合求解器（可选）

- 精确满足 $J s = 0$，内层建立仿射关系 $\mu = \mu_0 + M_\Gamma \Gamma$，外层对 $n_\Gamma \times n_\Gamma$ 方阵系统做 Newton 求 $p(\Gamma) = 0$。
- 局限：仅支持方阵后缘；粗网格可能出现多根或近零模态（高条件数）；失败时抛 `potential-jump Kutta ...`。

## 5 回退规则

仅当调用方未锁定（pinned）闭合且 `kutta="potential_jump"` 抛出求解失败异常时，复用同一组算子自动回退到 `pressure`，并显式记录 `kutta_requested`、`kutta_effective`、`kutta_fallback`。可微梯度路径不静默回退，失败即报错。

## 6 数值验收与状态检查

早期原型 `panel/p1_solution_status.py` 已随 SciPy 旧求解链退役。现役 PyTorch 主线统一通过以下机制拦截数值发散或病态解（**不作为气动精度门**）：

- **固定尾迹**：`nonlinear.success`、`pressure_kutta_acceptance`（检查有限性、残差下降与 Kutta RMS）及约束降维秩/条件数诊断（见 `panel/p1_solve_torch.py` 与 `panel/p1_lifting_g2.py`）；
- **自由尾迹**：§8 定义的 L1 工程收敛检查（内层求解通过、几何/接触审计通过、无冻结与步长坍缩、映射/步长 `< geometry_tol` 及近 4 状态载荷滑窗）。

## 7 反传内存与显存架构

固定尾迹可微链（`panel/p1_cst_gradient.py`、`panel/p1_assembly_torch.py`、`panel/p1_triton_kernels.py`）通过三项机制兼顾低显存与高 GPU 利用率：

1. **自定义隐式节点 `_FixedWakeImplicit` / `_PotentialJumpImplicit`**：前向在 `no_grad` 下求解并仅缓存状态、因子与弱形式矩阵；反向解伴随方程 $H^T \lambda = \partial J / \partial z$（或闭合转置 LU）后，对一阶标量目标执行单次一阶 VJP（同时支持外壁 `xyz` 与作动盘参数 `disk_params`），避免二阶计算图。支持 `solve_device="cuda"` 将全流程线性代数（Cholesky/三角解/SVD/QR/Gauss–Newton/伴随回代）、尾迹基直接收缩与稀疏面梯度保留在 GPU 上运行，避免稠密 `(n_face, 3, ndof)` 梯度张量与主机回传。
2. **融合 FP64 Triton 反向核（CUDA + Triton）**：`_CachedWeakDoublet.backward` 在 CUDA FP64 下自动启用 `triton_weak_doublet_bwd`（同时支持壁面 `A` 自面奇异与尾迹 `W` 直接 `source_basis` 收缩），将 $(F\times S\times Q)$ 内层反传融合为单次核发射并输出 $O(S)$ 源几何余切，再由一次轻量 `_source_invariants_torch` VJP 精确合成顶点梯度（与 PyTorch FP64 相对误差 $\sim 10^{-14}$）。
3. **逐源块 Checkpoint / 目标分块回退（CPU 或无 Triton CUDA）**：通过 `cuda_assembly_chunks(..., for_grad=True)` 与逐源块 `checkpoint(use_reentrant=False)` 将反向峰值内存控制在单块量级（典型 1700 面约 1.8 GB，6428 面约 1.30 GB）。

## 8 自由尾迹迭代与双层收敛判据

`solve_steady_free_wake`（面片）与 `solve_filament_free_wake`（涡线）均以固定尾迹解为第 0 步，外层迭代推进尾迹并重解壁面与环量。

| 关键参数 | 默认值 | 说明 |
|---|---|---|
| `iterations` | 6（面片）/ 16（涡线） | 最大更新次数 |
| `relaxation` | 0.25 | 几何松弛因子 |
| `geometry_tol` | `2e-3` | 未松弛映射残差与有效步长门限（参考弦长比） |
| `load_window` | 4 | 载荷滑窗状态数（近 4 个连续状态） |
| `load_cl_tol / cd_tol / cm_tol` | `1e-3 / 1e-4 / 5e-4` | 载荷滑窗极差门限（$C_L, C_{D,\mathrm{pressure}}, C_{M,y}$） |
| `min_backtrack_factor` | `0.125` | 防止极小回溯步伪装收敛 |
| `slip_tol / cp_jump_tol` | `1e-2 / 1e-2` | L2 物理平衡诊断参考门限（不阻塞 L1 工程收敛） |
| `stop_at_engineering` | `False`（Web/工程入口按需开启 `True`） | 满足 L1 工程收敛后提前停机 |

### 双层收敛解耦规则（强制）

大迎角强扭转区离散面片存在随 $|C_L|$ 增长的网格截断底板，因此**迭代停机与工程收敛判定严格解耦于局部连续平衡残差**：

1. **L1 工程收敛（`engineering_converged`，主返回值 `converged`）**：
   - `inner`：内层壁面与 Kutta 求解通过，载荷有限；
   - `contacts` / `geometry`：**当前步**经显式接触审计确认无穿壁、无预存接触冲突、无非邻接自交（严格区分 `unchecked` / `passed` / `failed`；未开启每步 `intersection_guard` 时在进入停机或返回收敛前强制执行末态 `geometry_audit`；早期瞬态接触不永久污染后续干净步）；
   - `mobile`：无轴向停滞冻结节点（面片路径）；
   - `map` & `step`：各组未松弛映射与上一步实际位移的活动节点面积加权 RMS 均 `< geometry_tol`（相邻三角形面积集总，除以参考弦长，排除附着点）。`map_rms`、`step_rms` 按组取大；`raw_map_residual` 与位移峰值仅诊断；
   - `not_collapsed`：上一步全局回溯因子至少为 `min_backtrack_factor`，且实际/请求位移低于该门限的活动节点比例不超过 25%；
   - `loads`：近 `load_window` 物理空间状态载荷极差满足 `CL < load_cl_tol`、`CD_pressure < load_cd_tol`、`CM_y < load_cm_tol`（$M>0$ 压缩流每步先经 `apply_gothert_loads` 恢复物理载荷再计滑窗与历史）。
2. **L2 物理平衡诊断（`balance_diagnostics`、`balance_checks`、`physical_equilibrium`）**：
   - 独立报告全尾迹面积加权 `area_normal_slip_rms`、`area_cp_jump_rms`、均值绝对残差及载荷归一化值（除以 $\max(1, |C_L|)$），仅供网格加密与算法研究参考，**不阻塞单网格工程收敛**。
   - 仅当调用方显式要求强平衡不动点（如 `stop_at_equilibrium=True` 或自由尾迹精确隐式伴随）时检查 `physical_equilibrium`。

### 接触诊断与流向插排

涡线求解结果的 `first_wall_contact` 记录首个被碰壁检查拒绝的候选运动：包括迭代、尾迹组、从后缘起算的零基排和列、壁面三角形索引及接触分类。回溯可能随后找到有效步；这个字段只定位问题，不代替末态审计或 L1 判据。混合模式的近远尾迹分界（`near_wake_split`）随当前尾迹网格、来流和避障参数计算；扫角只复用壁面算子。避障距离设为零只禁用主动绕行，近端面片与远端涡线仍参与各自的碰壁审计。

每步记录 `wall_target_correction_max`：在松弛、镜像投影与回溯之前，比较带避障目标和只保留弧长推进及桥接释放的目标，报告节点最大差值。`wall_recovery_correction_max` 单独记录被接受的步中，碰壁后备修正额外移动的最大距离。两者都以求解弦长无量纲化，分别在求解坐标系计算；前者可能来自被拒步，后者只随推进成功的步报告，二者都不是实际总位移，也不改变 L1。用来识别不会因碰壁本身暴露的几何强推；大偏移若缺乏载荷、网格和涡核对照，不能作为新方案改善的依据。

流向插排保持后缘节点、沿材料线的环量基及镜像对角线，未选中的条带保留原连接。在镜像成对的尾迹组上应选相同的插排位置。遇到接触时优先对局部条带做对照，勿改壁面网格或接触容差来掩盖失败。

### 自由尾迹推进选型与参照

当前基线是稳态弧长推进：沿每段当地速度方向重建尾迹，松弛后耦合重解壁面及环量。固定轴向站位的旧面片推进在强卷起或轴向速度接近零时受限；弧长对照见 `09cf199` 与 [arclength.json](../verification/concept_sweep/arclength.json)。正则化连续面片仍可作对照，不能仅凭表示方式推断它能解下游碰壁。

| 已有路线 | 证据与适用范围 |
|---|---|
| 近壁去除向内速度、按弧长修正位置，异组涡线诱导用较宽涡核 | `b38f252` 在原六构型基准从 46/48 到 48/48。当前[不同几何的冻结复验](../verification/panel_physics/README.md#multiwing-freewake-contact)仍为 11/15，不可把旧基准当作复杂半模的覆盖率。现役位置投影已含按列锁绕行侧的启发式；另有 `_coherent_ribbon_obstacle_project` 按包围盒推移连续列，当前没有调用点，不视为独立通过验证的方案。 |
| 近场面片、远场正则涡丝，隐式单层弱源回馈壁面 + Uhlman 泊松压力恢复 | `fixed_rows` / `obstacle_adaptive` 与 `near_wake_mode="w1_strands"` 统一通过 `couple_rotational_wake_basis_to_ops` 单步隐式耦合远端涡丝诱导速度基与壁面切速基（复用缓存的 $M = LL^T$、白化壁面算子 $L^{-1}A$ 与 $\mathrm{null}(J)$），并叠加闭式 Rosenhead–Moore Uhlman 有旋总压跃升 $\Delta C_{p,\mathrm{Uhlman}} = 2H/U_\infty^2$。`w1_strands` 冻结单排 `W1` 领口并在下游采用无横向连边一维多站位外推滑移（保持涡段中点距固壁 $> 4\times$ 差分步长，消除内势 $\Phi_{\mathrm{int}}=0$ 跳变干扰与跨部件横向撕裂）。 |
| 修正后缘桥接及近壁初值，再连续释放 | `d75dba8` 解耦内蕴弦长并拦截 U 形桥接，`9133b5b` 用壁面法向引导受阻初值。冻结鸭翼对照中拆桥仍有下游拦截，且改变了环量连接。局部同侧滑移研究原型最多救回 2/4，另两点仍自交或未达 L1，未启用。 |

外部方法提供三种可区分的对照：

- **稳态弧长松弛。** 本地 OpenVSP 源码 `db456f703` 的 `src/vsp_aero/Solver/Vortex_Trail.C:606`，显式稳态分支以 `下一节点 − 上一节点 − 段长 × 单位速度` 为残差，沿下游顺序松弛。与 DPanel 弧长更新同类；该函数没有逐段实体接触审计。用 VSPAERO 对照后翼载荷和力矩趋势时，不能以它给出载荷证明尾迹没有穿壁。本地 `WBCAERO` 副本提供算例和可执行产物，未找到可核实推进逻辑的源码或说明。
- **逐时步脱落与对流。** NASA PMARC（Ashby 等，NASA NTRS `19890003183`）在旧 VSAERO 基础上提供时间步进尾迹；DUST（Tugnoli 等，2021，DOI `10.1016/j.ast.2021.106804`）让尾迹面片向下游对流后转为涡粒子，使远场不必维持一张连通网格。DUST 的单翼非定常算例还显式启用 `PenetrationAvoidance`（`0.6.0-b:test_unsteadiness/DUST_simple_wing/dust.in`）。粒子避壁不等于相邻粒子连成的整张材料面无穿壁。全场时间推进需要额外的壁面耦合和尾迹更新，当前只作研究备选。
- **让相交附近的诱导速度保持有限。** Ribeiro、Ferreira 与 Casalino（2024，DOI `10.1016/j.ast.2023.108775` §2.2、§5.5）把部分下游尾迹从势面元改为带有限核的速度涡线，并把诱导速度计入壁面边界条件和压力计算。这与仓库混合方向接近，直接解决的是尾迹穿过物面附近时的数值奇异性。论文的机翼使用给定尾迹，旋翼使用自由尾迹；作者明确观察到有限时间步仍容许一些旋翼尾迹涡线穿过机翼。

冻结流场上的局部轨迹只能用来筛选推进方案；正式验收时必须把相邻材料线接回整片尾迹，并重算壁面、环量与载荷。双尾撑和鸭翼对照见[推进与强推复验](../verification/panel_physics/README.md#freewake-transport-comparison)：个别轨迹绕行成功，并未让整体收敛。优先检查推进映射、后缘释放和下游障碍的耦合位置，依次排查后再考虑替代尾迹表示；不要把扩大排斥距离视为工程改进。最终按原 L1 判据、载荷趋势和耗时验收。

### 自由尾迹开边界

有限核涡带与正则化面片均去除末排横向闭合涡。沿来流延伸半无限拖曳涡，Rosenhead–Moore 轴向积分上限取 +1。面片按有向边端值及面内线性变化的六点 Gauss 积分延伸。核半径平方按材料弧长增长 `rc0² + diffusion*s`，面、边按节点平均弧长取值，射线冻结在末排，壁面不弥散。弥散面片使用 Duffy 积分。固定尾迹与旧版无核探针保留原边界。
壁面 W 单独拼接沿来流 24c 的刚性延拓，沿用末排环量基；自由节点、接触、面积统计、回放均不包含延拓片。

## 9 硬件、线程与进程约束

| 约束 | 说明 |
|---|---|
| 单一解释器 | 统一 `myml` 环境（路径见 [AGENTS.md](../AGENTS.md)） |
| 设备分工 | 装配与速度探针支持 CPU / CUDA FP64（自动或显式选择）；中小规模稠密线代（QR/SVD/Cholesky）在 CPU 上更快，默认保留 CPU 线代 |
| 进程隔离 | 同一 Windows 进程内避免先调用 PyTorch 后调用 SciPy LAPACK（可能触发访问冲突）；基准与验证脚本按需分进程执行 |
| 线程控制 | 对比测试与证据复算统一设 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`；Web/日常计算默认 4 线程 |
| 非生产依赖 | 生产求解链不依赖 JAX；OpenVSP 仅通过 `PYTHONPATH` 供外部对照调用 |

### 自由尾迹的有限核

涡带对弯曲四边形两种 P1 剖分等权积分 W，操作仅用于积分；拓扑和碰撞使用原网格。各涡段用 Rosenhead–Moore 积分，半径平方为 (core_radius × chord)² + diffusion × s，s 是当前材料线到段中点的弧长。diffusion 具有长度单位，几何缩放时同步缩放。材料面片的正则化场直接积分壁面与尾迹；用面内势跃梯度重建两侧速度，仅用于 L2 诊断。
