# P1 & P2-Polar 任务清单：大迎角自由尾迹工程化与层面 A 底层算法提速

> **定位**：本文是 P0（工程收敛与物理平衡解耦、去除 `physical_accuracy_accepted`、仓库基线固化）完成后的现役任务清单，供统筹调度与 Astra 按序执行。当前聚焦 **层面 A（纯白盒数值与算法创新，暂不引入黏性/黑盒 ML 模型）**：按序完成 **P1 全部四项** 及 **P2 固定尾迹扫角复用**。当前进度快照以根目录 [STATUS.md](../STATUS.md) 为准。

---

## 一、阶段目标与验收红线

**总目标**：
1. **P1（自由尾迹工程闭环）**：让自由尾迹（有限核涡带/弧长推进 + 正则化材料面片两条子路线）在 **−5° 至 20° 大迎角、高梢根比及多翼强干扰构型** 下达到高效、鲁棒、可对比的工程可用状态；结合远尾迹面片尺度控制、显式涡核正则化与 Anderson 加速等白盒算法创新，解决高迎角发散、远场碰撞和迭代慢的问题。
2. **P2-Polar（固定尾迹扫角复用）**：在固定尾迹主线上实现“单次装配 + 单次矩阵分解 + 多迎角热启动极曲线求解”，将工程极曲线扫角耗时压缩一个数量级。

### 统一工程验收四指标（每项 P1 任务交付必填）
1. **成功率**：目标构型 −5°~20° 扫角的 **L1 工程收敛率**（见 [NUMERICS.md](NUMERICS.md) §8：`engineering_converged`）。
2. **载荷与离散稳健性**：工程收敛后继续迭代的载荷漂移（$\Delta C_L < 10^{-3}$、$\Delta C_D < 10^{-4}$）、展向加密与对角线翻转下的载荷敏感性。
3. **效率**：单点与扫角端到端耗时（标注 CPU/CUDA 与面片规模）。
4. **物理趋势**：多翼强干扰构型（鸭翼/串列翼/主翼+平尾）下后翼升力与俯仰力矩相对固定尾迹的变化方向，以及与 VSPAERO 自由尾迹的趋势对比。

### 本阶段冻结范围（禁止擅自投入工时）
- 暂停：黏性边界层/失速修正模型与黑盒神经网络代理（留待本阶段完成后再立项）。
- 暂停：二维钝后缘变分环量（Taha 理论 / `panel/base_pressure.py` / `tools/variational_circulation.py`）。
- 暂停：全势流 P2（`potential/`）。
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

## 三、后续预备清单（上述五项全部完成后开启）

- [ ] **P2-1 固定尾迹工程精度包络签发**：对齐压缩性（Prandtl-Glauert）与几何细节，完成 2–3 个公开 Euler / VSPAERO 标模对齐，给出低速附着流适用区间与定量误差带；在 Web 与 CLI 中明确引导“诱导阻力看 Trefftz `CDi`，压力阻力需达到 `design`/`check` 档”。
- [ ] **P2-2 规模扩展（10k+ 面级）**：评估远场低秩压缩 / FMM 或混合精度加速以突破 $O(N^2)$ 瓶颈。
- [ ] **P2-3 恢复可微设计优化闭环**：基于固定尾迹伴随 + 冻结末次自由尾迹外循环更新，将参数化优化重新接入 Web / CLI 稳定基线。
- [ ] **P3 物理+AI 混合增强（暂缓立项）**：可微黏性/失速修正层、神经网络自由尾迹热启动器、伴随驱动自适应网格/局部涡核策略。

---

## 四、Astra 执行交接协议

每启动一个任务时，Astra 必须严格遵守以下闭环：
1. **先读契约**：核对本清单对应条目与 [AGENTS.md](../AGENTS.md) 工程优先准则，不擅自扩大范围。
2. **先写/更新测试**：围绕该任务的验收标准补充微观单测，避免靠调参凑数。
3. **跑证并报指标**：P1 任务必报「成功率 / 载荷与网格稳健性 / 耗时 / 物理趋势」四行结论与复现命令；P2-Polar 必报「数值等价误差 / 扫角加速比 / 预分解与单角耗时」。
4. **收口落盘**：更新 `STATUS.md`、在本文勾选 `[x]`、完成本地 `master` 小步提交后，再进入下一项。
