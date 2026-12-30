# 接口与仓库契约

本文规定目录职责、生产调用链、自动外壁/放样/对称与可微接口、默认值、输出字段及异常语义。数学模型见 [MODEL.md](MODEL.md)，数值实现见 [NUMERICS.md](NUMERICS.md)。

## 目标导向加密

`panel.adjoint_amr.adaptive_solve(mesh, alpha_deg, wake_mode="fixed", rounds=2, wall_growth=.25, wake_insert_rows=2, objective="CD_pressure", device="cpu")` 面向左右对称、由 candidate_mesh 自动挤出的结构化材料尾迹。支持 fixed、free_filament 和 free_sheet，采用 pressure Kutta。目标可为 CL、CD_pressure 或二元权重 (wL,wD)。返回最终 mesh、state、converged、levels 及 total_seconds；自由尾迹未达 L1 时停止加密。wall_growth=0 只插排，wake_insert_rows=0 只改壁面。

每轮冻结当前材料坐标，对壁面及尾迹一次反传；自由尾迹附着边随壁面动，刚性延拓随末排动，固定尾迹随整条材料线平移。壁面用梯度恢复误差乘镜像配对法向导数绝对值，选择共形共享边二分，不分割附着线。每组根据相邻流线方向差乘节点梯度模的区间总分选排，整排插入后用原弯曲几何热启动。默认 strategy="adjoint"，对照 recovery 用恢复误差，uniform 优先最长边，两者均二分最长流向区间。高密参考保留原离散外形和后缘，误差只衡量这组离散差异。涡线最终 L2 诊断使用相同核半径、弥散率的开边界正则化面片场。

复现：`python -m tools.amr_study --case all --out verification/concept_sweep/amr.json`。medium 组从同一中密度外壁重新求解，时间不含公共网格生成。

## 1 目录职责

| 目录 | 职责 | 状态 |
|---|---|---|
| `panel/` | 核心 P1 Galerkin 白盒求解器（**Track 1** 固定尾迹 / **Track 2** 自由尾迹，见 [docs/README.md](README.md)）、自动外壁、放样网格、隐式伴随；另含独立的 `panel/neural/` 物理-AI 模块（共享 `SurfaceOperatorTrunk`、5 通道 `PanelOutlet(cp, u_e, phi)` 与 `FEATURE_SCHEMA_V5` `(16, 15, 3)`） | **唯一生产主线** |
| `models/` | 神经网络训练实验目录：`panel_surrogate/`（DPanel 代理 $\hat{F}_p$）与 `rans_head/`（Panel→RANS 头 $F_a$），含各自 `experiment_records.md`；权重/图表/日志 gitignore | **模型产物仓库** |
| `tools/` | 工程 CLI、基准与验证脚本；`tools/web/` 本地浏览器工作台；`tools/neural/` P3 训练与评估工具 | **活跃** |
| `vspapi/` | 独立 OpenVSP / VSPAERO 客户端（纯层零依赖） | **外部对照** |
| `test/` | pytest 分层测试套件（微观 + `macro` 宏观） | **活跃** |
| `cases/` / `benchmarks/` | 几何算例输入与解析标模参照表（`benchmarks/calibration/reference.json`） | **输入与基准** |
| `verification/` | 冻结参考数据（`json`/`npz`/对照图） | **数据目录** |
| `docs/` | 核心技术规格与 P1 路线图 | **文档** |
| `runs/` | 运行产物（gitignore），按 `cases/`、`benchmarks/`、`studies/`、`verification/`、`scratch/` 分层 | **临时/运行产物** |
| `tools/vspaero_bench/` | VSPAERO / Trefftz 基准对照辅助模块 | **外部对照** |

## 2 生产调用链

```text
tools/web/solve_runner.solve_fixed / solve_free   (Web 求解入口)
tools/web/grass_runner                            (Web 固定拓扑梯度入口)
        ↓
panel/p1_cst_gradient.fixed_wake_geometry         (固定尾迹可微包装)
panel/automatic_wake.exterior_load_vjp            (统一无标签外壁 VJP)
        ↓ 或直接
panel/p1_lifting_g1.solve                         (单翼适配器 -> combine_wings)
        ↓
panel/p1_lifting_g2.solve_multi                   (统一多组求解核)
        ↓
panel/p1_solve_torch.solve_multi_torch            (PyTorch 前向求解)
```

自由尾迹外循环入口：
- `panel/p1_steady_free_wake.solve_steady_free_wake`（连续 P1 材料面片自由尾迹）
- `panel/p1_filament_free_wake.solve_filament_free_wake`（有限核涡线/涡带自由尾迹）

### 关键函数签名

| 函数 | 关键参数 | 位置 |
|---|---|---|
| `solve_multi` | `(mesh, alpha_deg=5., *, kutta=None, kut_weight=5., max_nfev=80, operators=None, device='cpu', galerkin_order=3, pressure_recovery='area', symmetry=None, mach=0.0, disks=())` | `panel/p1_lifting_g2.py` |
| `solve_multi_torch` | `(mesh, alpha_deg=5., *, kutta='pressure', kut_weight=5., max_nfev=80, operators=None, device='cpu', pressure_recovery='area', disks=(), disk_inflows=None)` | `panel/p1_solve_torch.py` |
| `fixed_wake_geometry` | `(wing, xyz, wake, reference_area, alpha_deg, max_nfev, ..., kutta=None, pressure_recovery='area', disks=(), disk_params=None)` | `panel/p1_cst_gradient.py` |
| `solve_steady_free_wake` | `(mesh, alpha_deg=5., *, kutta='pressure', iterations=6, relaxation=0.25, transport='nodal', stop_at_engineering=False, intersection_guard=False, disks=(), ...)` | `panel/p1_steady_free_wake.py` |
| `solve_filament_free_wake` | `(mesh, alpha_deg=5., *, kutta='pressure', iterations=16, relaxation=0.25, core_radius=0.05, stop_at_engineering=False, disks=(), ...)` | `panel/p1_filament_free_wake.py` |

> `solve` 仅包装 `combine_wings([wing])` 后调用 `solve_multi`；传入旧单翼加权（`wall_weight != 1` 或 `jump_weight != 6`）直接 `ValueError`。

## 3 无标签外壁、对称放样与可微接口

### 无标签全外壁与镜像对称

- `panel.automatic_wake.candidate_mesh` 与 Web 全壁 JSON（`schema="dpanel.full_wall.v1"`，含 `coordinates`、`faces`、`reference_area`、`reference_chord`、可选 `moment_reference`）默认 `symmetry=True`：输入为闭合全展外壁（或经 `panel.neural.exact_bridge.build_panel_mesh` 输入 `y >= 0` 开边界水密半模），求解仅积分右半测试面并合并镜像自由度。非对称网格显式传 `symmetry=False`。
- 自动识别外法向一致外壁上的下游尖脊：除楔角、下游指向与至少 3 站连通门禁外，强制检验横流平面 $(y, z)$ 双侧法向对立（$(\mathbf{n}_{i,yz}\cdot\mathbf{n}_{j,yz}) / (\|\mathbf{n}_{i,yz}\|\|\mathbf{n}_{j,yz}\|) \le -0.35$）与流向薄片跨度过滤，剔除 90° 翼尖平端盖折角、翼身正交接缝和短钝尾锥折痕；同壁镜像尖脊对沿避开背鳍的最短流向路径连续连接（`continuous_root=True` 默认开启，桥接节点沿当地外法向微抬），三维非结构翼身/挂架 T 型交界角点在同段保留 $\ge 2$ 个干净站时自动沿同段内侧干净站贯通常值环量并豁免局部压力 Kutta。`build_panel_mesh` 默认 `wake_collision_mode="soft_core_w1"`（Track 1 单排近后缘解析领口 + 无网格半无限精确/弥散闭合）；`tools.web.wake_display` 自动将零涡量机身支割线（`root_bridge`）分离至 `bridge_cuts` 元数据，仅向 Web 视图输出真实 `sharp_te` 后缘线与单排解析领口。Track 2 自由尾迹传 `wake_collision_mode="deflect"`（或由自由尾迹入口自动恢复多排结构化网格）。
- 统一纯几何表面网格器（`panel.contour_skin.mesh_contour_skin` / `panel.universal_mesher.mesh_geometry_universal`）不读取任何数据集标签或 CAD 零件 ID，输出经 `panel.mesh_quality.evaluate_surface_mesh_quality`（`G1–G5` 门禁：开边界半模拓扑与零自交、单元长宽比与角度、前缘曲率加密与亚面元薄钝后缘收缩、封闭内腔分层射线粗化、尺度与乱序不变性）准入的 `y >= 0` 水密半模（上限 `4,000` 面）。
- 自动材料片前向推进支持 `transport="edge"`（沿流向边平均相邻面速度）与默认 `transport="nodal"`（用于裁切网格及研究型自由伴随）。

### 参数化对称放样与网格档位

- `tools.design_library.design_mesh(name, config="design")` 提供六种工程构型（`crm`、`bwb`、`joined`、`box`、`twin_tail`、`blunt_aft`），支持 `screen`（快筛）、`design`（默认）、`check`（加密复核）三档，或自定义 `panel.loft_mesh.MeshConfig(chord, span, half_body, clustering, taper_bias, reference_chord)`。
- 弦向采用均匀+余弦混合分布并按局部弦长缩放格数，翼根与机身共节点，翼尖按弦向条带封口。
- `panel.adaptive_mesh.refine_wall(mesh, alpha=8., growth=0.30, device="cuda")` 支持对镜像直挤出外壁做一次性局部二分加密（在一次扫角或优化前复用，不参与拓扑重划求导）。

### 统一外壁载荷导数（VJP）

- `panel.automatic_wake.exterior_load_vjp(mesh, alpha_deg, mode="fixed", seed=(1., 0.), assembly_device=None, solve_device=None)` 返回压力 `[CL, CD]`、加权目标对外壁顶点坐标的梯度及诊断；将梯度作为 `torch.autograd.grad(xyz, q, grad_outputs=gradient)` 的种子即可映射到任意参数化（CST、GRASS、隐式曲面 `panel.implicit_wall.implicit_wall_xyz`）。`fixed_wake_geometry`、`fixed_candidate_loads`、`face_sensitivity`、`frozen_gradient` 与 Web `solve_runner` 均支持透传 `solve_device="cuda"` 以在远程/大显存 GPU（如 RTX PRO 6000）上全 GPU 执行前向与反传。
- 形状微扰阶段必须冻结截面站位、面连接、对角线、尖脊与尾迹映射；重划网格后须在新设计点重建。
- `mode="free"` 仅限未裁切强平衡研究算例；工程优化阶段优先使用冻结末次尾迹伴随（`panel/face_sensitivity.py` 即采用此口径）。

## 4 默认值（按入口）

| 入口 | 壁面方程 | `kutta` | `pressure_recovery` |
|---|---|---|---|
| `solve_multi` / `solve` / `solve_multi_torch` / `fixed_wake_geometry` | Galerkin（唯一） | `pressure` | `area` |
| `tools/web/solve_runner` / `grass_runner` | Galerkin（唯一） | `production` → `pressure` | `area` |
| `tools/calibration` / `tools/concept_sweep` | Galerkin（唯一） | `pressure`（或显式传参） | `area` |

## 5 输出字段契约

| 分组 | 字段 |
|---|---|
| 配置回显 | `alpha_deg`、`mach`、`beta`、`compressibility`、`kutta`、`wall_formulation="galerkin"`、`pressure_recovery`、`backend`、`device` |
| 状态解 | `mu`、`gamma`、`cp`、`group_results`（每组 `CL_pressure` / `CL_gamma` / `gamma` / `gamma_y` / `Gamma_integral` / `wall_faces` / `wake_triangles`） |
| 载荷积分 | `CL`、`CL_gamma`、`lift_area`（$L_\gamma / q$）、`CD_pressure`、`CM_y`、`force`（均为纯机体气动力）；有作动盘时额外输出 `propulsion`（含 `CL_thrust`、`CD_thrust`、`CL_prop`、`CD_prop`、`CL_total`、`CD_total`、`CM_y_total`、`coupling`、`coupling_iterations`、`coupling_residual` 与逐盘 `disks` 明细）；CLI/Web 固定尾迹附加 `CDi`（Trefftz）、`CDi_method`、`drag_guidance` |
| 方程残差 | `jump_rms`、`signed_kutta_rms`、`pressure_kutta_rms`、`wall_rms`、`wall_dual_rms`、`linear_constrained_rank`、`linear_singular_min` |
| 非线性状态 | `pressure_status`、`pressure_success`、`pressure_message`、`pressure_nfev`、`pressure_seconds`、`nonlinear`、`solve_seconds` |
| 自由尾迹收敛 | `converged`（= `engineering_converged`）、`engineering_converged`、`physical_equilibrium`、`balance_diagnostics`、`engineering_tolerances`；逐轮 `history[i]` 含 `engineering_checks`、`load_window_span`、`balance_checks` |

## 6 异常语义

| 条件 | 异常 / 行为 |
|---|---|
| `kutta` 非法值 | `ValueError("kutta=pressure, signed_speed or potential_jump")` |
| `pressure_recovery` 非法值（含退役的 `face`） | `ValueError("pressure_recovery must be area or quadratic")` |
| `potential_jump` 失败且未 pinned | 自动回退 `pressure`，显式写 `kutta_requested/effective/fallback` |
| `potential_jump` 失败且 pinned（可微路径） | 直接抛错 |
| 约束耗尽全部自由度 | `ValueError("All independent mu/Gamma DOFs consumed by constraints")` |
| TE 恢复缺同岸入射面 / `quadratic` 亏秩 | 显式 `ValueError` |
| 可微路径遇到接触裁切约束 | `ValueError("Wake contact constraints are not supported by this derivative path")` |

## 7 测试与环境契约

- 统一 Python 环境与 OpenVSP 路径约定见 [AGENTS.md](../AGENTS.md)（外部对照用法见 [vspapi/README.md](../vspapi/README.md)）。
- 核心测试契约见 [VALIDATION.md](VALIDATION.md) 与 [test/README.md](../test/README.md)；当前基线数字只记 [STATUS.md](../STATUS.md)。

### 自由尾迹选路

无下游裁切的规则材料线调用 `solve_filament_free_wake`（`core_radius=0.035` 为参考弦比例，可传 `local_chords={组名: 各附着站弦长数组}`，`diffusion=0` 关闭弥散）；多部件下游碰壁/跨尾翼切割构型推荐设 `near_wake_mode="w1_strands"`（冻结单排 `W1` 解析领口 + 下游无横向连边独立流线涡丝 + 隐式单层弱源壁面耦合 + Uhlman 有旋压力恢复 `state["uhlman_dcp"]`，Web 显示层自动输出单排领口三角面与下游一维 `wake_strands` 折线）。多流体区间或机身显式面片裁切用 `solve_steady_free_wake(transport="nodal", core_radius=.035)`；结构化面片可选 `transport="arclength"`。`anderson_m=0` 关闭加速。

### 固定尾迹批量极曲线、亚声速压缩性与阻力口径

`panel.p1_lifting_g2.solve_polar_multi(mesh, alphas_deg, symmetry=True, assembly_device="cuda", mach=0.0)` 按输入顺序返回与 `solve_multi(..., mach=mach)` 相同的状态列表。也可持有 `FixedWakePolarSolver(mesh, ..., mach=0.0)`，逐次调用 `.solve(alpha)`。`mach` 范围为 $[0, 0.7]$（超界抛 `ValueError`），变换网格与预分解在实例初始化时一次完成；传入预装配 `operators` 且 `mach` 不一致时抛 `ValueError`。几何、尾迹和参考量必须在实例存续期间保持不变。实例持有上一角的解，不跨并发求解共享。设 `warm_start=False` 仅关闭热启动。

首次求解缓存白化矩阵、单位 x/z 来流响应、约束零空间与压力壁面 QR；后续用上一接受状态加上线性响应增量预测。`setup_seconds` 包含装配与首次建立分解的时间。自动尾迹调用 `solve_active_wakes(..., mach=0.0)` 时可在同一次扫角中传入共用的 `polar_cache={}`（缓存键含 `mach`），每角仍复核活性与移除后的载荷偏差。

`python -m tools.web.solve_runner --surface surface.json --out runs/scratch/polar --alphas -5 0 4 12 20 --mach 0.3 --assembly-device cuda` 输出 `result.json`，含 `polar`、`topologies`、`setup_seconds`、`mean_solve_seconds`、`mach`、`beta`、`compressibility` 与 `drag_guidance`。固定尾迹诱导阻力以 Trefftz `CDi`（各片平面 Trefftz 理想项之和，不含片间交叉项）为主口径，压力阻力 `CD_pressure` 仅建议在 `design`/`check` 档位参考；粗网格（`screen` 或 `<800` 面）自动置 `drag_guidance.mesh_coarse_warning=true` 并在 CLI/Web 提示。速度复现：`python -m tools.polar_reuse --case taper10 --out verification/concept_sweep/polar_reuse.json`。

### 推进器作动盘接口（`panel/actuator_disk.py`）

- 固定尾迹仅 M=0，正半模使用镜像对转。盘环不得穿入实体，允许穿过尾迹；不支持与 Web 自适应加密同时开启。双向模式以盘面外来速度的面积平均更新工作点，含其他盘及镜像、排除自身。固定 CT/Tc 不会自动调推力；要模拟定转速桨对入流的响应，请给 CT、CP、J 和对应曲线或斜率。无旋喷流不计算轴扭矩，功率是理想动量估计。
- 桨盘速度以自由流速度归一。名义 J = V∞/(nD) 用于推力和扭矩归一化；轴向 J_eff = J × (u_in · axis) 用于双向性能表或斜率，斜率以 J 为基点。单向指定 CT/CP 保持不变。反向入流不在模型范围内。带盘分片须有直接求解版本、盘工作点与面平均场，调试读取也拒绝历史叠加场。
- `propulsion.coupling_converged` 表示**返回工作点**的最大逐盘未松弛速度残差是否满足 `coupling_tol`。外部冻结入流不视为自洽解。仅当双向迭代和壁面求解均通过时才可用作教师。形状伴随冻结盘入流，不含外层固定点导数。
- 滑流沿指定盘轴，按外来入流均值反馈；不能解析桨盘分区负荷、滑流弯折/收缩、翼后黏性亏损或叶片脉动。位置检查命令：`python -m tools.verify_disk_positions --workers 3 --out runs/verification/actuator_disk/positions.json`；可追加 `--case tractor pusher tandem --span 12 16 24 32` 比较展向网格。

- 数据类 `ActuatorDisk(center, axis=(1,0,0), diameter=..., hub_diameter=0., CT=..., CP=..., J=..., rpm=..., vinf=..., Tc=..., Qc=..., swirl=True, spin=1, mirror_spin='counter', loading='conway_elliptic', coupling='two_way', ct_curve=None, cp_curve=None, dCT_dJ=None, dCP_dJ=None, ...)`（默认双向耦合与异向对称对转镜像；设 `swirl=False` 启用无旋流涵道/喷气模式；支持 `ActuatorDisk.from_dict` 反序列化）。
- `solve_multi`、`FixedWakePolarSolver`（支持跨迎角与推力复用预分解）、`solve_filament_free_wake`、`solve_steady_free_wake`、`fixed_wake_geometry`、`fixed_candidate_loads` 与 `face_sensitivity`（支持冻结双向收敛入流 `disk_inflows`）均接收 `disks=()`；可微路径支持传入可求导张量列表 `disk_params` 同时反传壁面 `xyz` 与盘参数梯度（兼容 CPU 与 `solve_device="cuda"`）。
- CLI 与 Web：`tools.web.solve_runner` 支持 `--disks '<json>'`（或 JSON 文件路径），兼容单点固定/自由尾迹、极曲线扫角、`--sensitivity` 及远程 SSH GPU 透传；Web 3D 侧栏提供螺旋桨/无旋流涵道双模式、RPM+$V_\infty$/$J$/$T_c$ 切换与实时圆盘/滑流预览，并在「只读对照」下拉列表内置 VSPAERO 3.57.1 牵引桨与 TU Delft `TUD-PROWIM-CAMB`（常规/翼尖）3 项可克隆风洞对照算例。
