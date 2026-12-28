# P1 & P2-Polar 任务清单：大迎角自由尾迹工程化与层面 A 底层算法提速

> **定位**：本文是 P0（工程收敛与物理平衡解耦、去除 `physical_accuracy_accepted`、仓库基线固化）完成后的现役任务清单，供统筹调度与 Astra 按序执行。当前聚焦 **层面 A（纯白盒数值与算法创新，暂不引入黏性/黑盒 ML 模型）**：P1-1~P1-4 与 P2-Polar 已验收，已完成实现与基准（面数收益取决于目标和预算，见 STATUS）：**P1-5（截断起动涡修复与 L1 判据修正）** 与 **P2-AMR（固定/自由尾迹统一伴随自适应加密）**。当前进度快照以根目录 [STATUS.md](../STATUS.md) 为准。

---

## 一、阶段目标与验收红线

- [x] 固定尾迹作动盘的跨片速度、返回入流残差、教师出口与半模多位置对照（见 [接口](INTERFACE.md#推进器作动盘接口-panelactuator_diskpy)）。
- [x] 对滑流面内积分，检查轴向进距比与串列双向诱导，复核前后、上下、翼尖、外侧、倾斜与串列位置的跨网格稳定性。
- [x] 固定尾迹带盘求解贯通制标、形状导数与读回，明确不可压和冻结盘入流的边界。
- [x] 固定尾迹教师分别验证白盒收敛与壁面场准入；并行制标发布前可恢复，发布后复核原分母与分片再跳过求解。
- [x] 实现高精度外壳上的曲率与厚度尺寸场，按表面距离限制渐变并单次调用 Gmsh；用三例真实 BlendedNet 和薄翼、圆钝后体、独立双翼评估。
- [x] 新轮廓壁面按实际半模三角形数执行 4,000 上限；用两档网格复查 BWB 前缘位置、法向、固定载荷与首次尾迹接触。
- [ ] 在 4,000 实际壁面上限内，通过同一原生铺网保留窄缝和连续折线，复验 T 尾、双尾撑和鸭翼，定位壁面插值与后缘释放的独立误差。
- [x] 从三角外壁提取连续共享轮廓，并让单次 Gmsh 在同一尺寸场下生成壁面；完成三例真实 BWB 和三个解析几何对照。
- [x] 在 Web 预览区连通已验证的半模样例和当前 STEP 几何生成；网格进入正式求解前另过生产准入。
- [x] Web 七库、全部随机及 freeAss 实时入口统一从原始几何建网；面场按新壁面投影，历史记录仍使用原网格。
- [ ] 统一网格生产准入：补齐狭缝、接缝附近的几何逼近与拓扑，比较同面数下的前缘法向、后缘和共同参考面气动量，观察实际端到端耗时。
- [x] 实现不含下游面片的半无限 P1 直条带势与速度，与同长度显式尾迹逐点核对；单列延长到无穷远的影响。
- [x] 将已通过接触检查的固定尾迹按相同支撑和势跳压缩直尾段，保持 Track 1 的特征契约。
- [ ] 验收固定尾迹紧凑算子及其伴随；自由尾迹先验证保守近场到远场的交接和墙面耦合，再按四项工程指标评价。
- [ ] 用单一 3D 后端把连续特征曲线约束和参考面投影接入自适应过程；在相近面数下核对退役二维领圈的前缘偏差、法向和光滑度，并验证独立双翼的切边和间距。
- [x] 对照 BlendedNet 的初始上下壁面、桥接区间和首次碰壁；确认分组早于碰撞推移，且固定求解完成不代表后缘势跳和载荷正确。
- [ ] 从高精度几何识别有连续双侧壁面支撑的后缘区段，保持互不相连的真实尾迹；只修正通过双侧检查后的局部释放段。复核多翼、固定壁面场和 Track 1 `v5`，保留固定尾迹影响算子。
- [ ] 修复固定尾迹的异常壁面压力，复验窄缝、前缘与后部改形下的压力、切向速度和载荷响应；按冻结计划核对各几何族有效产量。
- [ ] 补充后置和串列外部参考，复核翼尖小增量和非均匀入流。

**总目标**：
1. **P1（自由尾迹工程闭环）**：让自由尾迹（有限核涡带/弧长推进 + 正则化材料面片两条子路线）在 **−5° 至 20° 大迎角、高梢根比及多翼强干扰构型** 下达到高效、鲁棒、可对比的工程可用状态；结合远尾迹面片尺度控制、显式涡核正则化与 Anderson 加速等白盒算法创新，解决高迎角发散、远场碰撞和迭代慢的问题。
2. **P2-Polar（固定尾迹扫角复用）**：在固定尾迹主线上实现“单次装配 + 单次矩阵分解 + 多迎角热启动极曲线求解”，将工程极曲线扫角耗时压缩一个数量级。

### 统一工程验收四指标（每项 P1 任务交付必填）
1. **成功率**：目标构型 −5°~20° 扫角的 **L1 工程收敛率**（见 [NUMERICS.md](NUMERICS.md) §8：`engineering_converged`）。
2. **载荷与离散稳健性**：工程收敛后继续迭代的载荷漂移（$\Delta C_L < 10^{-3}$、$\Delta C_D < 10^{-4}$）、展向加密与对角线翻转下的载荷敏感性。
3. **效率**：单点与扫角端到端耗时（标注 CPU/CUDA 与面片规模）。
4. **物理趋势**：多翼强干扰构型（鸭翼/串列翼/主翼+平尾）下后翼升力与俯仰力矩相对固定尾迹的变化方向，以及与 VSPAERO 自由尾迹的趋势对比。

### 本阶段冻结范围（禁止擅自投入工时）
- 暂停（本清单范围内）：黏性边界层/失速修正与黑盒神经网络代理；P3 智能增广气动已独立为 **Track 1（固定尾迹 + 特征 `v5` + 纯五折 CV）**，按 [ROADMAP_P3_NEURAL.md](ROADMAP_P3_NEURAL.md) 推进；本清单聚焦 **Track 2（白盒自由尾迹 `dpanel_solver_v7`）**。
- 暂停：二维钝后缘变分环量（Taha 理论，`panel/base_pressure.py` 已移除）。
- 暂停：全势流 P2（`potential/` 已移除）。
- 暂停：高容差（`1e-9`）自由尾迹全耦合隐式伴随（`panel/material_adjoint.py`）；有需要时以冻结末次自由尾迹伴随（`panel/face_sensitivity.py` 路线）替代。
- 禁止：在单一粗网格上为了将局部 `normal_slip_rms` / `wake_cp_jump_rms` 压低至绝对阈值 `0.01` 而继续堆砌 `normal`/`joint` 线性化或探针外推补丁。

---

## 二、可执行任务列表（按依赖顺序）

- [x] Web 逐迎角色标与 CUDA 优先装配。

- [x] 批算结果栏提供逐角切换按钮，与视图迎角选择同步。

- [x] Web 接入层面 A：接触诊断、弧长与 Anderson、涡核与弥散、多翼分组载荷、固定尾迹复用扫角和逐角三维回放。
- [x] 面片尾迹局部限步失败时全局减半回退；Web 固定与自由尾迹扫角隔离逐角异常，保留其余结果。

### [x] P1-1：解除大迎角翻折锁死与全局单标量回溯（限时收口）

- **当前状态（commit `276f757` 已完成主体）**：
  - 已落地相邻步 45° 增量翻折门禁、面积下限与逐节点 `0.5c` 局部缩步；`dense` 加密双翼 −5°~20° 已实现 **8/8 (100%)** L1 收敛，`taper10` −5°~4° 已实现 **4/4** L1 收敛。
  - 剩余唯一阻塞：`taper10` 8°/12°/16°/20° 在第 5 步报扫掠凸包自交（`451/448`、`387/384`、`323/320`），同时原始映射残差已达 `0.73–3.54`（根因叠加了远尾迹拉伸过长、无核翼尖奇异速度与水平锁死 $x$）。
- **收口要求（不恋战，严控工时）**：
  1. 核查 `panel/p1_coupled_material_wake.py` 的 `geometry_audit` 自交检测（`convex_overlap(swept[i], swept[j])`）：判断 `taper10` 8°–20° 碰撞面元对究竟是**异步扫掠包络误报**（A 移入 B 刚离开的位置，同一时刻并未相交）还是**同一时刻真实自交**。
  2. 若为异步包络误报，将自交检查升级为**同步时刻/终点三角形相交检测**（并对碰撞面元对优先局部缩步而非整片冻死），同时保留壁面穿透检测不放松；
  3. 若同一时刻已因无核奇异速度与水平 $x$ 锁死产生真实拧结，**严禁在 P1-1 中继续堆砌复杂几何补丁**，记录实测诊断后直接关闭 P1-1，交由 P1-2 与 P1-3 从物理根因解决。
- **验收标准**：
  - [x] 相邻步角度与面积门禁、逐节点步长限制和局部缩步；相交优先局部缩步，穿壁保留全局缩步。
  - [x] `dense`（10 展向格双翼）20°、`taper10`（10:1 梯形翼）4° 材料边推进无 `blocked_geometry` 且达到 L1。
  - [x] 完成 `taper10` 8°–20° 同步相交 vs 包络误报诊断（误报则修复并重跑验收；真拧结则记入诊断并移交 P1-2/P1-3 闭环）。
  - [x] 渐进卷起超过 90°、单步翻转、面积坍缩、局部限幅不冻结内翼均有回归测试。
  - [x] `test_p1_steady_free_wake.py` 与 `test_p1_steady_free_wake_guards.py` 全绿。
  - 复现：`python -m tools.wake_step_study --case all --out verification/concept_sweep/wake_step.json`。
- **交付动作**：更新 `STATUS.md`、勾选本项并独立 commit。

---

### [x] P1-2：来流初始挤出、远尾迹面片尺度控制、弧长推进与 Anderson 加速

- **背景与根因**：
  - **视觉与诊断发现**：[panel/automatic_wake.py](../panel/automatic_wake.py) 第 167 行采用 `s*s * wake_chords` 二次拉伸且沿机体 `+x` 水平挤出，导致下游远场尾迹面片呈二次方放大（大梢根比翼尖长宽比超 50:1），在卷起过程中大面片极易相互碰撞；同时自由尾迹推进锁死 `x_new[:, 0] = ref[:, 0]`，在 12°–20° 大迎角下造成首步大跳变、加密首排擦碰厚翼上表面及 $V_x \to 0$ 卷起区失稳。
  - **算法提速机会（层面 A）**：当前简单阻尼不动点迭代（固定 `relaxation=0.5`）需 15–26 步；引入轻量 **Anderson 加速（Type-II）** 可在严格保持同一物理不动点的前提下大幅压缩步数。
- **改动范围**：
  - `panel/automatic_wake.py`、`panel/p1_steady_free_wake.py`、`panel/p1_filament_free_wake.py`、`tools/web/solve_runner.py`
- **具体要求**：
  1. **来流方向初始挤出**：自由尾迹初始化支持沿来流方向（或近后缘平分角向来流平滑过渡）生成初始尾迹几何，消除大迎角第 0 步大跳变与近后缘假接触。
  2. **远尾迹流向尺度控制（消除越远面片越大易互撞问题）**：重构自由尾迹流向分站分布（如近/中场卷起区 `0..4c` 采用均匀或温和增长比 `r <= 1.25`，远场采用单独平直截断/低增长尾段或限制单段最大长宽比），替代自由尾迹中过激的 `s*s` 二次拉伸，从几何上杜绝远场巨型面片互撞。
  3. **保段弧长推进模式（`transport="arclength"`）**：参照 `p1_filament_free_wake.line_target` 沿每条材料线按单位速度方向保持段长推进，不再锁死机体 $x$ 坐标、不再依赖 $V_y/V_x$ 除法；保留 `edge`/`nodal` 向后兼容，严格保证 `symmetry=True` 镜像投影与附着点不动。
  4. **层面 A 白盒加速（Anderson 加速）**：在自由尾迹外层不动点迭代中提供可选的 Type-II Anderson 加速（历史窗口 `anderson_m` 默认 `4`，带正则化与安全回退：若加速步被几何/接触门禁拒绝则自动退回常规松弛步），对比开启前后的步数与耗时。
- **验收标准**：
  - `stream`（12 段流向加密双翼）在 12°/20° 下零接触告警并实现 L1 工程收敛；
  - 远尾迹下游面片流向拉伸比受控，20° 卷起检查无远场巨型面片互撞；
  - 双翼 20° 达到 L1 工程收敛所需步数显著减少（目标 **≤ 8–10 步**）；
  - 均匀斜流（$\alpha=20^\circ$、$\Gamma=0$）弧长推进解析不动点单测通过（最大节点漂移 $< 10^{-12}$）；
  - Anderson 加速与常规松弛收敛到同一工程解（$|C_{L,\text{AA}}-C_{L,\text{base}}| < 10^{-4}$）。
- **交付动作**：更新 `STATUS.md`、勾选本项并独立 commit。

---

### [x] P1-3：显式涡核正则化（含流向弥散）、GPU 速度核批处理提速与双路线固化

- **背景与根因**：
  - 无核 P1 双侧有限差分探针将正则化尺度隐式绑定于 `0.055 * sqrt(area)`，导致网格越加密翼尖奇异速度越大（`dense` 外缘条带对角线翻转导致 `CD_pressure` 跳变 **−8.21 counts**，`taper10` 大迎角翼尖诱导速度爆炸），且每面需 12 次势函数求值，耗时高。
  - 仓库已有现成的 CUDA 批处理正则化面片速度核 [panel/p1_regularized_sheet_velocity_torch.py](../panel/p1_regularized_sheet_velocity_torch.py)（`TorchRegularizedP1SheetField`），尚未接入自由尾迹主循环；涡带路径 [panel/p1_filament_free_wake.py](../panel/p1_filament_free_wake.py) 的 `filament_velocity` 目前还是 NumPy 循环。
- **改动范围**：
  - `panel/p1_steady_free_wake.py`、`panel/p1_filament_free_wake.py`、`panel/p1_regularized_sheet_velocity_torch.py`、`tools/web/solve_runner.py`、`docs/NUMERICS.md`、`docs/INTERFACE.md`
- **具体要求**：
  1. **引入与网格解耦的显式涡核半径** $r_c$：
     - 支持常核半径（默认 $r_{c0} \in [0.02c, 0.05c]$，默认建议 `0.03c`）及**流向弧长增长的温和弥散核** $r_c(s) = \sqrt{r_{c0}^2 + \delta \cdot s}$（物理上对应尾涡向下游的自然黏性/湍流扩散，同时彻底稳定远场密集卷起，避免远尾迹缠绕碰撞）。
     - 保留局部弦长自适应核比例接口（如 `core_radius_mode="chord"` / `"local_chord"`，供大梢根比翼尖验证对比）。
  2. **CUDA/Torch 速度核提速**：
     - 涡带路径：将 `filament_velocity` 移植为 Torch/CUDA 批处理 Rosenhead-Moore 核（支持每段独立核半径 $r_c(s)$），彻底消除 CPU NumPy 瓶颈；
     - 材料面片路径：在 CUDA/Torch 下接入 `TorchRegularizedP1SheetField`（或等价批处理解析正则化核）替代 12 点势函数有限差分。
  3. **固化自由尾迹两条子路线分工**：
     - **有限核涡带/弧长推进（常规主力）**：用于无下游实体裁切的单翼、双翼、鸭翼、串列翼、常规布局主翼+平尾大迎角批算；
     - **正则化连续材料面片（复杂干扰专用）**：用于尾迹撞击下游机身/多流体区间显式裁切的复杂构型。
  4. **核半径与网格稳健性定量验证**：
     - 在 `dense` 双翼 20° 与 `taper10` −5°~20° 上测试 $r_{c0} \in \{0.02c, 0.035c, 0.05c\}$ 及流向弥散开关、展向加密与外缘条带对角线翻转。
- **验收标准**：
  - `taper10`（10:1 梯形翼）在 −5°~20° 全迎角实现 **8/8 (100%)** L1 工程收敛（无 `blocked_geometry`）；
  - `dense` 双翼 20° 外缘条带对角线翻转引起的 $C_{D,p}$ 跳变从 −8.21 counts 显著收敛（目标 **< 2 counts**）；
  - 核半径敏感性与展向加密报告写入 `verification/concept_sweep/`（JSON）；
  - 单点大迎角自由尾迹（1000–2000 面，CUDA）端到端耗时控制在**数秒级**（显著快于 12 点势函数差分基线）；
  - 现有双路线单测与 Web `solve_runner` 接口全绿。
- **交付动作**：更新 `STATUS.md`、勾选本项并独立 commit。

---

### [x] P1-4：多翼强干扰与工程构型大迎角自由尾迹基准验证

- **背景与根因**：
  - 需要用真实工程强干扰与复杂构型（而非仅 224 面粗双翼）端到端验收 P1 成果，并与外部 OpenVSP / VSPAERO 自由尾迹对标物理趋势。
- **改动范围**：
  - `tools/concept_sweep.py`、`tools/vspaero_compare.py`、`test/test_concept_macro.py`、`docs/VALIDATION.md`
- **具体要求**：
  1. 建立 **3 组高价值自由尾迹工程基准算例**（统一一条 `python -m` 命令复现，结果写入 `verification/concept_sweep/`）：
     - **近距鸭翼 + 串列翼**（−5°~20° 扫角，重点记录后翼 $C_L$ 与整机 $C_{M,y}$ 相对固定尾迹的差异）；
     - **类 CRM 客机设计库**（`screen`/`design` 档，主翼尾迹扫过平尾，检验带机身与双尾迹耦合下的工程收敛率与耗时）；
     - **10:1 梯形翼 + 30° 后掠翼**（−5°~20° 扫角，检验强卷起稳定性）。
  2. **外部趋势对照**：使用本地 OpenVSP / VSPAERO 自由尾迹对至少 2 组代表性构型（如近距双翼/串列翼或后掠翼）做同几何、同迎角极曲线趋势对比，记录 $C_L(\alpha)$、$C_{M,y}(\alpha)$ 及后翼载荷分配差异。
- **验收标准**：
  - 上述 3 组基准全迎角（−5°~20°）L1 工程收敛成功率 **≥ 95%**，零崩溃、零假阻塞；
  - 给出清晰可复现的固定 vs 自由尾迹工程差异报告及与 VSPAERO 的趋势对照结论；
  - 全部非宏观 + 宏观相关 pytest 通过。
- **交付动作**：更新 `STATUS.md`、`docs/VALIDATION.md`、勾选本项并独立 commit。

---

### [x] P2-Polar：固定尾迹多迎角扫角复用（算子装配与矩阵分解一次完成）

- **背景与根因（层面 A 效率核心升级）**：
  - 当前每次调用 `solve_multi(mesh, alpha_deg)` 即使传入 `operators`，[panel/p1_solve_torch.py](../panel/p1_solve_torch.py) 仍会在每个迎角重复执行 Cholesky(`M`)、三角求解 `B = L^{-1}[A, W]`、零空间 `null_space([J, K])`、后缘速度映射 `matched_te_velocity_maps` 以及 [panel/p1_pressure_kutta_torch.py](../panel/p1_pressure_kutta_torch.py) 中 `TorchStructuredPressureKutta` 的 `N × N` QR 分解。
  - 实际上，对于固定几何与固定尾迹，上述算子、零空间基、压力恢复映射及壁面 QR 分解 **100% 与迎角 $\alpha$ 无关**；即使是非线性 `pressure` Kutta，每个新迎角只需在缓存的 QR 分解上做线性右端项组合（$\cos\alpha\, b_x + \sin\alpha\, b_z$）和极小规模（`ng × ng`）Woodbury/Gauss-Newton 热启动迭代即可求解。
- **改动范围**：
  - `panel/p1_solve_torch.py`、`panel/p1_pressure_kutta_torch.py`、`panel/p1_lifting_g2.py`、`panel/automatic_wake.py`、`tools/concept_sweep.py`、`tools/web/solve_runner.py`（及对应单测 `test/test_p1_polar_reuse.py`）
- **具体要求**：
  1. **封装可复用的固定尾迹极曲线求解器**（如 `FixedWakePolarSolver` / `solve_polar_multi(mesh, alphas_deg, ...)`）：
     - 单次完成：`assemble_galerkin_multi`（支持 `symmetry=True` 与 CUDA）、Cholesky(`M`)、白化矩阵 `B`、零空间 `basis`（`[J, K]`）与 `reduction`（`J`）、`TorchPressureModel`、以及 `TorchStructuredPressureKutta` 的壁面块 QR 分解缓存；
     - 预计算单位来流基向（$U_x=(1,0,0), U_z=(0,0,1)$）对应的白化右端项与线性初值响应；
     - 按有序迎角列表依次推进，并用**上一迎角的收敛解（$\gamma$）作为下一迎角的非线性热启动初值**（`warm_start`），大幅压缩 `pressure` Kutta 牛顿步数。
  2. **自动尾迹兼容（`solve_active_wakes`）**：
     - 对无标签闭合外壁自动尾迹，支持跨迎角复用同一套有效尾迹的已分解算子；若某迎角触发尾迹活性集合变更，仅对该变更拓扑重建缓存，不静默错用。
  3. **接入 CLI 与 Web**：
     - 在 `tools/concept_sweep.py` 中启用复用扫角；
     - 在 `tools/web/solve_runner.py` 提供 `--alphas` 极曲线批量模式（返回完整 $C_L(\alpha), C_{D,i}(\alpha), C_{D,p}(\alpha), C_{M,y}(\alpha)$ 极曲线 JSON，并附带单次预分解耗时与单迎角平均求解耗时）。
- **验收标准**：
  - **数值严格等价**：复用极曲线求解器在 `pressure` / `signed_speed` / `potential_jump` 闭合及 `symmetry=True/False` 下，与逐点独立调用 `solve_multi` 的偏差满足 $|\Delta C_L| < 10^{-10}$、$|\Delta C_{D,p}| < 10^{-10}$、$|\Delta C_{M,y}| < 10^{-10}$；
  - **显著提速**：在 `design` 档典型构型（1000–3000 面，如 `taper10` 或类 CRM）上跑 15 个迎角（−5°~20°），相比逐点独立求解实现 **≥ 5× 端到端提速**（单迎角热求解进入毫秒~数十毫秒级），结果记录至 `verification/concept_sweep/polar_reuse.json`；
  - 新增 `test/test_p1_polar_reuse.py` 全绿，且全量非宏观 pytest 零回归。
- **交付动作**：更新 `STATUS.md`、`docs/INTERFACE.md`、勾选本项并独立 commit。

---

### [x] P1-5：消除远尾迹截断起动涡假象与修正 L1 过度严格单点判据

- **背景与实测根因（2026-12-14 BWB 8°/12°/16° Web 实测定位）**：
  1. **末排人工起动涡下扎**：16° BWB 主尾迹（第 0→6 排）平滑上扬（机身中心线 `+1.7°..+3.3°`），但最末排（第 7→8 排）中心线骤然下扎 **`-32.3°`**、内翼 `-25.3°`、中/外翼 `-6.8°`。根因在于有限长偶极片（`p1_regularized_sheet_velocity._edge_traces`）和有限涡环（`p1_filament_free_wake.wake_ring_segments` 的 `lines[-1, :-1]` 带 `-values`）都在 `wake_chords=4.0` 截断边闭合了一条人工横向起动涡 $-\Gamma(y)$，在末排诱导出强人工下洗并搅乱远场速度。
  2. **L1 单点硬判据过严**：8° 第 7 步起 `loads=True`、末 5 步 $\Delta C_L = 1.7\times 10^{-5}$，却因最差单点 `raw_map_residual = 0.0024 > 0.002` 判不收敛；16° 第 12–13 步 `loads=True`（4 步极差 $\Delta C_L = 5.4\times 10^{-4}$），却因单个翼尖点局部缩步 `< 0.125` 导致全局 `not_collapsed=False`、且 `sheet` 路径缺少流向弥散造成末排甩尾自交。
- **改动范围**：
  - `panel/p1_filament_free_wake.py`、`panel/p1_regularized_sheet_velocity.py`、`panel/p1_regularized_sheet_velocity_torch.py`、`panel/p1_steady_free_wake.py`、`panel/automatic_wake.py`、`tools/web/solve_runner.py`、`tools/web/static/index.html`、`tools/web/static/app.js`、`docs/NUMERICS.md`、`test/test_p1_steady_free_wake.py`、`test/test_p1_filament_free_wake.py`
- **具体要求**：
  1. **消除截断起动涡（半无限远场延拓）**：
     - **速度核（`filament` 与 `sheet` 双路线）**：移除下游末排截断边的人工横向闭合涡 $-\Gamma(y)$，改为从末排节点沿来流方向 $\hat{\mathbf{u}}_\infty$ 发射**半无限长正则化拖曳涡射线**（Rosenhead-Moore 射线积分上界直接取 `+1`），使末排流向速度连续无跳变；
     - **壁面影响矩阵 `W`**：在自由卷起段（如 `0..4c`）末排之后自动拼接一段**刚性平直远场延拓片**（沿来流方向延至 `≥ 20c–30c`，仅参与壁面影响 `W`、不参与自由尾迹节点更新与碰撞检查），消除短尾迹截断边对升力和末排形态的污染。
  2. **修正 L1 过度严格的单点判据**：
     - 保留 L1 载荷滑窗门禁（$\Delta C_L < 10^{-3}$、$\Delta C_{D,p} < 10^{-4}$、$\Delta C_{M,y} < 5\times 10^{-4}$）及 `inner`、`mobile`、`contacts`；
     - 将 `map` / `step` 几何收敛判据从“全尾迹 100% 节点 $L_\infty$ 最大值 `< geometry_tol`”升级为**工程稳健统计量**（如主尾迹区面积加权 RMS 或 P95 分位 `< geometry_tol`，不再让远端 1 个甩尾翼尖点绑架已稳定的整机收敛；全点 `max` 保留为诊断字段）；
     - 修正 `not_collapsed`：仅在**全局回溯因子 `< min_backtrack_factor`** 或**大比例活动节点（如 > 25%）同时被严重限幅**时判为坍缩，单个或少数翼尖点局部限幅不再否决整机。
  3. **对齐 `sheet` 流向弥散与 Web 默认选项**：
     - 为 `sheet` 路径（`TorchRegularizedP1SheetField` / `solve_steady_free_wake`）补齐可选流向弥散核 $r_c(s)$，与 `filament` 对齐；
     - Web 下拉框将「自由（涡线）」置于「自由（面元）」之前作为常规自由尾迹首选推荐，并展示远场延拓与核心 L1 诊断。
- **验收标准**：
  - **起动涡消除验证**：BWB 16° 最末排中心线仰角从 `-32.3°` 恢复平滑正仰角（与前排转角差 `< 10°`），`wake_chords=4` 与 `wake_chords=12` 载荷一致性显著提高；
  - **BWB 8°/12°/16° 实测**：`free_filament` 与 `sheet` 双路线均实现 **3/3 L1 工程收敛**、零自交受阻，收敛后继续 5 步载荷漂移 $\Delta C_L < 10^{-4}$；
  - 既有自由尾迹单测与非宏观 pytest 零回归（同步复核 P1-4 关键构型并记录与 VSPAERO 对比变化）。
- **交付动作**：更新 `STATUS.md`、`docs/NUMERICS.md`、勾选本项并独立 commit。

---

### [x] P2-AMR：统一伴随驱动自适应加密（固定尾迹 + 冻结尾迹自由尾迹）

- [x] Web 接入开放远场诊断、逐角加密预算与策略、各级载荷统计和 Cp 加密区叠加。

- **背景与定位（层面 A 差异化核心能力）**：
  - 仓库已具备 [panel/adaptive_mesh.py](../panel/adaptive_mesh.py)（基于偶极梯度跳跃的对称共形壁面加密原型）与 [panel/face_sensitivity.py](../panel/face_sensitivity.py) / [panel/p1_cst_gradient.py](../panel/p1_cst_gradient.py)（对 `xyz` 和 `wake_xyz` 均可微的 PyTorch 隐式伴随）。
  - 采用**冻结尾迹伴随（Frozen-Wake Adjoint）**（不触碰被冻结的 `1e-9` 全耦合伴随），用同一套可微架构同时实现**固定尾迹壁面加密**、**自由尾迹壁面加密**与**自由尾迹流向自动插排**，用更少面元达到更高工程精度。
- **改动范围**：
  - `panel/adaptive_mesh.py`、`panel/face_sensitivity.py`（可新增 `panel/adjoint_amr.py`）、`panel/p1_filament_free_wake.py`、`panel/p1_steady_free_wake.py`、`tools/amr_study.py`、`test/test_adjoint_amr.py`、`docs/INTERFACE.md`
- **具体要求**：
  1. **固定 + 自由尾迹通用的「伴随驱动壁面自动加密」**：
     - **固定尾迹**：计算目标泛函 $J$（支持 `CL`、`CD_pressure` 或组合加权 $w_L C_L + w_D C_D$）对壁面面元的伴随灵敏度 $|\partial J/\partial n_f|$，与局部流场梯度误差 `recovery_indicator` 组合为目标导向误差指示 $\eta_f^{\text{adj}} = \eta_f \cdot (|\partial J/\partial n_f| + \epsilon)$，驱动对称共形边二分加密（保持闭合外壁、对称镜像与后缘附着线拓扑）；
     - **自由尾迹**：先跑至 L1 收敛 → **冻结当前弯曲 3D 尾迹** → 复用完全相同的壁面伴随计算 $\eta_f^{\text{adj}}$ 并加密壁面（受前翼卷起涡冲刷的后翼/平尾敏感区自动加密）→ 用上一轮弯曲尾迹热启动，精修数步至 L1 收敛。
  2. **自由尾迹「伴随驱动流向自动插排」**：
     - 在冻结当前自由尾迹下，一次反传同时计算目标泛函对尾迹节点的伴随灵敏度 $|\partial J/\partial \mathbf{x}_{\text{wake}}|$；
     - 结合每排尾迹的**几何卷起曲率**（相邻排法向转角/流线弯曲度）计算流向排得分 $S_k = \sum_{f\in\text{row }k} |\partial J/\partial \mathbf{x}_f|\cdot \kappa_f$；
     - 在得分最高的流向区间自动插入新尾迹排（不改动壁面拓扑，兼容 `filament` 与 `sheet`，严格保持对称性与环量基沿材料线守恒），随后热启动收敛。
  3. **统一入口与定量基准**：
     - 提供 `adaptive_solve(mesh, alpha_deg, *, wake_mode="fixed"|"free_filament"|"free_sheet", rounds=2, wall_growth=0.25, wake_insert_rows=2, objective="CD_pressure", ...)` 接口与可复现脚本 `tools/amr_study.py`，同条件对比「均匀加密」vs「纯梯度加密」vs「伴随目标导向加密」。
- **验收标准**：
  - **微观单测（`test/test_adjoint_amr.py`）**：
    - 冻结尾迹伴随梯度 $\partial J/\partial \mathbf{x}_{\text{wake}}$ 与 $\partial J/\partial \mathbf{x}_{\text{wall}}$ 通过有限差分校验（相对误差 `< 1e-4`）；
    - 验证对称性、非负面积、附着线不变及尾迹流向插排后均匀斜流仍为精确不动点（漂移 `< 1e-12`）；
  - **工程基准（写入 `verification/concept_sweep/amr.json`）**：
    - 在至少 2 组构型（**BWB 或 10:1 梯形翼（固定 + 自由）** + **近距双翼/串列翼（自由尾迹，验证后翼受扰区与近场尾迹排自动加密）**）上，证明伴随自适应加密以**更少面元数/耗时**逼近高密参考网格的 $C_L / C_{D,p}$；
  - 全量非宏观 pytest 零回归。
- **交付动作**：更新 `STATUS.md`、`docs/INTERFACE.md`、勾选本项并独立 commit。

---

## 三、后续预备清单（上述任务全部完成后开启）

- [x] 完成 [面元法正确性审计与修复验收指南](../verification/panel_physics/README.md)，汇总七组对照、八项发现与复现方法。
- [x] 非镜像旋流用全模或明确拒绝。对照对转、同转和中线单桨，校验半模适用条件与载荷。（#1，`107248b`）
- [x] 多翼 Trefftz 计入互诱导或标明仅自诱导估计。验证压力 Kutta 闭合及判据对长度单位不敏感。（#2 `a4f2537`，#4 `1cc8966`）
- [x] L1 以最终几何接触及物理空间近四状态载荷为准，区分未检查与通过，维持 L2 独立报告。（#3 `b67c715`，#5 `580a826`）
- [x] 冻结尾迹敏感性与前向使用相同延拓和积分。无尾迹闭合体可微计算纳入作动盘，验证滑流局部质量守恒误差。（#6 `1cf22c3`，#7 `1bc9079`，#8 Conway 1995 闭式滑流）

- [x] **P2-1 固定尾迹工程精度包络签发**：对齐压缩性（Prandtl-Glauert）与几何细节，完成 2–3 个公开 Euler / VSPAERO 标模对齐，给出低速附着流适用区间与定量误差带；在 Web 与 CLI 中明确引导“诱导阻力看 Trefftz `CDi`，压力阻力需达到 `design`/`check` 档”。
- [ ] **P2-2 规模扩展（10k+ 面级，当前暂缓）**：按用户指示暂不投入 10k+ 面级低秩压缩 / FMM 扩展，优先推进推进器作动盘耦合与可微优化闭环。
- [x] **P2-Prop 推进器作动盘耦合（可微单/双向作动盘）**：已在固定与自由尾迹（涡线/面片）P1 Galerkin 求解器及隐式伴随链中落地纯 PyTorch FP64 **Conway (1995) 精确闭式解析滑流**作动盘模型（扁椭球坐标半整数幂严格无散轴/径向诱导、滑流外严格无旋、角动量守恒旋流、Bernoulli 总压跃升、单层源势弱壁面耦合、默认异向对称对转、单/双向入流耦合及纯机体+`propulsion`双口径），接入 CLI/Web 3D 与远程 GPU，并完成 OpenVSP/VSPAERO 3.57.1 对照与 TU Delft `TUD-PROWIM-CAMB` 公开风洞实验验证。
- [ ] **P2-3 恢复可微设计优化闭环**：基于固定尾迹伴随 + 冻结末次自由尾迹外循环更新（已完成面向 RTX PRO 6000 的融合 Triton 反向核与全 GPU 伴随优化），将参数化优化重新接入 Web / CLI 稳定基线。
- [x] **P3 原型审计**：[神经架构、标签、未见几何及切换成本](../verification/neural/README.md)。
- [x] **P3 半模实现复审**：[Gmsh 几何、DPanel 出口、标签、VJP 选模与回退成本](../verification/neural/README.md)。
- [x] **RANS 采样复审**：[真实测点覆盖、工况配对、入库缺口和外部数据](../verification/neural/README.md#rans-coverage)。
- [x] **本机 RANS 接入**：真实湿壁标签走通自由尾迹分折、修正头与纯 RANS 直接训练；已核对开关桨、最终收敛、未配对隔离、采点均衡和结果复用。见[实验记录](../models/rans_head/experiment_records.md)。
- [x] **外部数据全量复核**：选定的 4,719 个文件已核验，完成 COCOANet 3,513 个整机与半模载荷、力矩原点对照及 401 个构型的统一网格入口审计。见[复核与复现](../verification/neural/README.md#external-rans)。
- [x] **统一外皮入口**：freeAss 冻结构型 26/26 同皮乱序后顶点、连接与分区相同，成品面重入 26/26。原五库 13 例抽查通过。[契约与复现](../verification/neural/README.md#external-rans)。
- [x] **复杂整机建网**：COCOANet 401/401 个 STL 通过正侧开边界重网格，按几何检查拓扑、自交、面积、体积与狭长片，3,513 个工况有对应网格。
- [x] **训练教师隔离**：制标、统一分折、训练和配对权重统一采用固定尾迹；自由尾迹作为独立白盒工作推进。
- [x] **监督项诊断**：[A04 单批梯度回放](../models/rans_head/experiment_records.md#rans-gradient-probe)核对载荷分解和全局裁剪的影响；不代表全库。
- [x] **半模训练标签与固定尾迹复用**：S-A 训练网格由统一入口从已有外皮再生，沿对称面裁切有拓扑源场，记录局部映射支持并复用审核投影。A04/D01 合格 RANS 5/5 完成固定尾迹配对，复用同马赫数的线性系统。
- [x] **本机独立训练准入与监督项计量**：保留审核合格但无固定尾迹输出的 S-A 样本供直接预测训练，分别统计教师失败与 RANS 有效性；统一测点分母，加入低频梯度诊断并用 A04 真实数据回放。
- [x] **外部 RANS 试训连通性**：接入已下载的 COCOANet，完成固定尾迹配对和按整机留出试训；保留失败分母。
- [x] **多部件混合批次**：修复补齐面元的无效弦长，原 84 条候选同批复验 83 条成功配对，并完成修正头训练和按飞机留出验证。
- [x] **固定尾迹升力复查**：定位薄钝后缘导致的尾迹碎裂，沿统一外皮入口恢复尖边；原 10 架 84 条前向重放，保留退化构型和最大误差。见[实验记录](../models/rans_head/experiment_records.md)。
- [x] **共享训练分折**：按几何和轨迹分组、按来源平衡工况，绑定重复外形；修正头和快代理共用公开五库，排除本机多翼。
- [x] **固定尾迹跨网格复核**：分开检查求解状态、固定马赫数升力趋势、三档载荷漂移和同网格连接引起的压力、切向速度及扰动势变化。见[复现入口](../verification/neural/README.md#shared-fixed-folds)。
- [x] **白盒到修正头的后缘传递**：自动网格按共边配对，统一训练、推理和代理监督，检查面序扰动、翼尖、半模拼批和原生环量对照。
- [x] **固定尾迹翼根连接**：分段后缘端点互斥匹配，原跨根路径失败时尝试对称外皮短路径，保留绕行与接触检查；分开诊断主翼和尾翼的影响，验证真实来流与跨网格波动。
- [x] **压力载荷漂移定位**：在相同原始外皮坐标上拆分压力载荷，核对各轴分解守恒，识别净变化集中区和局部抵消。
- [x] 后部几何扰动的保留壁面连接 / 重划网对照与尾迹诱导分解，见[实验记录](../models/rans_head/experiment_records.md)。
- [x] 同壁面隔离后部接桥影响，并证伪用固定的全局法向朝向筛选整机后缘；覆盖倾斜锐后缘半模反例。
- [x] 整机固定尾迹慢例耗时分解：优先优化尾迹生成与避障，保持几何验收与载荷一致。
- [x] 原皮截面区分内侧真实薄端、外侧锐后缘和平滑接线，保留几何探针与跨档记录。
- [x] 壁面加密逐段继承尾迹接线；用同外形同尾迹的加密与独立重划网对照，分开壁面离散误差与初始接线跳变。
- [x] 冻结壁面和白盒解，分离修正头的锐边提示与白盒的平滑接线；验证提示不会跨光滑接缝，并对真实压力做整机留出小样消融。
- [ ] **整机固定尾迹可靠性**：验证原皮后缘特征的继承和接线分离，解决残留的遮挡断开与载荷漂移，检查慢例。核对独立整机、真实 RANS 载荷、几何扰动响应及阻力口径后再决定是否恢复整折。
- [ ] **扩展到外部数据**：按来源核对首折制标、载荷趋势和梯度产量，复核自交失败的整机，未见几何收益需独立留折。
- [x] **DPanel 固定尾迹采样入口**：确定性布局分层、共同对照点加分散工况、按整机分折和轮换形状梯度；验证跨批前缀一致、冻结重放和断点复用。扩量和泛化验证见 P3。
- [ ] **外皮网格工程验收**：核对局部外形、独立后缘、场投影和力矩稳定性；解决双尾撑长宽比回归。多翼碰壁归独立白盒路线；按固定尾迹重测有效配对吞吐，禁止把建网率当制标率。
- [x] **多翼碰壁定位**：冻结的四个失败点已有排号和壁面定位；修正混合模式分界复用、远端审计与插排拓扑。[验证与复现](../verification/panel_physics/README.md#multiwing-freewake-contact)。
- [x] **自由尾迹推进选型复核**：核对现有弧长推进、近壁绕行和混合模式的证据，并对照 VSPAERO、PMARC、DUST 与有限核尾迹文献。[方法与取舍](NUMERICS.md#自由尾迹推进选型与参照)。
- [x] **多翼主动避障与首排释放对照**：在同一半模上分别重放不推移、弱修正、局部中点推进、镜像插排和鸭翼根部释放；增记候选与已接受后备修正的偏移量。见[试验与复现](../verification/panel_physics/README.md#freewake-transport-comparison)。
- [x] **已收敛点的主动修正敏感性先导**：T 尾 20° 的载荷对减弱修正不敏感，双尾撑 4° 则失去收敛。没有足够依据全局减弱避障。
- [ ] **多翼尾迹工程验收**：四个旧失败点仍失败。优先核对控制碰壁的局部尾迹连接是否同时影响后翼载荷或整机俯仰力矩，再扩大网格、涡核和外部对照。局部材料线无接触不能代替整张尾迹和载荷验收。
- [ ] **多翼有效覆盖**：优先用已下载导出核对来流、力矩参考点、收敛和分标签质量，验证未见构型收益，按可用配对/小时决定扩库。新增 RANS 求解暂缓。
- [x] **研发与验收原则**：白盒求解器与 P3 共用[研发判断与自我审查原则](../AGENTS.md#研发判断与自我审查原则)，按风险和用途区分日常迭代与正式验收。
- [x] **半模效率定位**：[本机 Gmsh、白盒伴随、正式 Fast 权重与展向统计复用对照](../verification/neural/README.md)。
- [x] **v9 纯几何半模复审**：[前次修复复验、拓扑反例、全自由尾迹与 PRO 6000 制标预算](../verification/neural/README.md#v9-review)。
- [x] **半模几何与教师契约**：分离几何拓扑、报告弦与输运尺度，保留 AMR 分区及锚点，统一自由尾迹教师和缓存校验，见 [v10 工程复验](../verification/neural/README.md#free-geometry)。
- [ ] **半模批量制标前验收**：已完成 `v13` / `dpanel_solver_v6` 全分母复验（[unified_mesh_freewake_v13.json](../runs/verification/unified_mesh_freewake_v13.json) & [dataset_wingtip_fidelity_v13.json](../runs/verification/dataset_wingtip_fidelity_v13.json)：5 数据集翼尖审计 `13/13` 通过；`26/26` `freeAss v9` 水密 `1,868–2,831` 半面、升力单调性 `26/26`、负升力异常 `0`、`blocked_step_collapse` `43 → 0`、`live_twin_boom_bridge_s1377907454` `7/7`、`conventional_wing_prop_s101` 4 档收敛 `24.645% → 3.281%`、`1–2` 组 `59/84 (70.2%)`、`3+` 组 `33/98 (33.7%)`、总 L1 `92/182 (50.55%)`、微观门禁 `89/89`）；仍待改善精确 2D 穿壁检测上线后显露的多翼薄壁擦碰（`box_joined_wing s=101`、`twin_fuselage s=202`）、`3–6` 组强干扰、`twin_boom_bridge_s202` 超密 `ms=0.52` 桥接跳变与 `geom_949`。
- [x] **P3 全量训练复审**：[冻结模型验证集全分母重放、跨入口反例与协作建议](../verification/neural/README.md)。
- [ ] **P3 数据与验收修复**：划分隔离、真实测点、交线部件归属、约束报告、独立评估及涡线面积门槛变更的四项对照。
- [ ] **P3 物理+AI 混合增强**：按 [P3 路线图](ROADMAP_P3_NEURAL.md) 分别验收跨几何载荷、壁面场、梯度、吞吐与可信度。

---

## 四、Astra 执行交接协议

每启动一个任务时，Astra 必须严格遵守以下闭环：
1. **先读契约**：核对本清单对应条目与 [AGENTS.md](../AGENTS.md) 工程优先准则，不擅自扩大范围。
2. **先写/更新测试**：围绕该任务的验收标准补充微观单测，避免靠调参凑数。
3. **跑证并报指标**：P1 任务必报「成功率 / 载荷与网格稳健性 / 耗时 / 物理趋势」四行结论与复现命令；P2-Polar 必报「数值等价误差 / 扫角加速比 / 预分解与单角耗时」。
4. **收口落盘**：更新 `STATUS.md`、在本文勾选 `[x]`、完成本地 `master` 小步提交后，再进入下一项。
