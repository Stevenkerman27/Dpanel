# 项目状态

更新：2026-12-29（分支：`master`，唯一状态入口；历史演变见 `git log`）。

**主线与基线口径（唯一定义表见 [docs/README.md](docs/README.md)）**：
- **Track 1（白盒固定尾迹）**：默认主线，也是**唯一锁定的 P3 训练与制标物理基线**（拒收自由尾迹分片、旧贴盘分片与来源不明权重）。
- **Track 2（白盒自由尾迹）**：独立白盒研发（按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 推进），不用于 P3 制标。
- **独立神经模块（`panel/neural/`）**：不属于 Track 1/2 本体，唯一现役特征契约 **`feature_version = "v5"`（`FEATURE_SCHEMA_V5`，`(16, 13, 3)`，`PanelOutlet` 5 通道 `(cp, u_e, phi)`）**。原文档偶见的 `Track 3` 编号已取消（本地多翼 CFD 工具统一称 `S-A RANS/`）。
- **范围冻结与单一环境**：见 [AGENTS.md](AGENTS.md)。

## 当前能力快照

### Track 1：白盒固定尾迹求解器与软核弱穿透耦合（W1）
- **基础与加速已闭环**：P1 Galerkin 弱壁面、`pressure` Kutta（无平方 R-SVD 缩放）、`area` 后缘恢复、3D Göthert 亚声速压缩性（$M \in [0, 0.7]$）、精确多翼 Trefftz `CDi`、`P2-Polar` 扫角复用（`10.14×`：`3.0495 → 0.3007 s`）与物理审计 #1–#8（`7/7`，见 [verification/panel_physics/README.md](verification/panel_physics/README.md)）。RTX PRO 6000（2 线程）GPU-First + 融合 Triton FP64 前/反向核：CRM `check` 6,664 面极曲线 `3.808 → 0.825 s`（`4.62×`），CRM `design` 3,236 面 `frozen_grad 44.977 → 0.844 s`（`53.3×`）、`face_sens 82.655 → 1.096 s`（`75.4×`）。
- **单排近后缘解析领口 + 无网格半无限精确/弥散混合闭合（`W1`, `wake_collision_mode="soft_core_w1"`）**：将每个升力组的物理尾迹网格收缩为紧贴真实锐后缘（`sharp_te`）的**单排短解析 P1 偶极领口**（`~0.11–0.18 c`），下游改为无网格半无限 $C^2$ 混合闭合：无遮挡条带直接在算子层装配虚拟解析远场偶极（与原全长解析尾迹在载荷、$C_p$、`v5` 特征及冻结尾迹伴随上保持 `< 1e-12` 机器精度等价），擦碰/穿体条带平滑过渡为自封闭 Stokes 半无限弥散涡片（$\sigma_{\mathrm{far}} \le 0.16 c$）+ Green 单层弱源耦合 $S_{\mathrm{weak}}(\mathbf{V}_{\mathrm{wall}}\cdot\mathbf{n})$；配合避开背鳍的最短机身贯通切口、三维翼身/挂架 T 型交界角点同段常值环量贯通豁免，以及 `wake_display` 分离隐藏零涡量光滑机身支割线（`root_bridge`），彻底消除了光滑机身上的伪后缘/伸出尾迹与交界处 Kutta 尖峰（`cocoa_1606` `minCp` 从 `-26.42` 降至 `-2.82`，显示尾迹面从 `3,192` 降至 `234`）。本机 `2` 架真实 `COCOANet` + `cases/freeass_showcase` 全部 `13` 族复杂多翼构型 **`15/15 (100%)`** 一次性通过准入与高分辨率近景核查（`te_kinds == ['sharp_te']`，光滑机身零伪后缘零尾迹片）。
- **不可压先验（`panel_mach = 0.0`）与 COCOANet 跨尺度复验**：单几何复用 1 次分解（真实 `mach` 透传至独立 $F_a$）；前版 267 例真实 RANS 无缓存试点 `267/267` `fixed_completed`。在 `v22 + W1` 下复跑 `COCOANet` 边界四构型（`150/158/704/790` × 3 档尺度 × `0°/4°/8°`）：建网 **`12/12`** 零失败且全尺度稳定保持 `2` 条脊线（消除了 `150/158` 跨档桥接切换），求解准入 **`35/36`**（仅 `704 scale=1 8°` 单点停于 `fixed_nonlinear_failed`），迎角单调性 **`ΔCL > 0: 24/24 (100%)`**、**`ΔCM_y < 0: 24/24 (100%)`**。
- **紧凑直尾段与推进器作动盘（Conway 1995 闭式解）**：无碰壁直尾段合并三例 BWB + 双翼 6° 最大 `v5` 差 `~5e−10`、载荷差 `<1e−13`；24c 解析延伸核对势相对差 `≤1.1e−13`。滑流面平均作动盘在半模直翼 8 位置 × 4 展向网格 × 无盘/单向/双向 **`96/96`** 通过（带盘当前限 `M=0`，后置/串列缺外部验证）。

### 统一纯几何表面网格（`v22`）与 Web 工作台
- **纯几何六向特征图表面网格器（Gmsh 5.0.0，`rans_smoothing_v22` / `gmsh5_contour_unified_v22`）**：零数据集标签、零 CAD 零件元数据，统一输出 `y >= 0` 开边界水密半模（上限 `4,000` 面），引入量化质量门禁 `G1–G5`（拓扑/零自交/`|V/V_ref-1|<3%`、单元质量 `p95_ar <= 2.35 / max_ar <= 10`、前缘曲率加密与亚面元薄钝后缘收缩 `t_TE <= min(0.45h, 0.025c)`、分层射线内腔粗化、1000× 尺度与乱序严格不变）。本机 **13 族 `freeAss` + 随机多翼 + 3 几何标模 `17/17 (100%)`** 一次性通过 `G1–G5` 并完成高分辨率特写核查（此前自交或体积拒收的鸭翼、T 尾、双尾撑全部达标）；超密 STL（`>26k` 面）增设快速拓扑保真预简化与超预算按比例重缩放。
- **Web 实时入口与 `.58` 七库端到端复验**：`.58` GPU 1 上按新单排领口 + 半无限精确/弥散闭合基线复跑 7 大公开 RANS 数据集（`BlendedNet`、`COCOANet`、`Double-Delta`、`OptiWing3D`、`MF-VortexNet`、`UAV-AID`、`PROWIM`，各抽 2 种子共 14 例）：**`13/14`** 一次性通过（其余 6 库 `12/12` + `cocoa_115_r8` 全过；唯 `cocoa_2335_r8` 物理场已从无软核 `minCp = -61.8` 平滑至 `minCp = -3.66`、`CL = 0.3337`、`pressure_rms = 1.35e-9`，但因单层弱源耦合抬高壁面底板 `wall_over_floor = 6.3` 在 `max_nfev` 停于 `gradient_relative = 1.2e-5 > 1e-6`）；已缓存 `6` 架 `COCOANet` 整机在 `0°/4°` 下 **`12/12 (100%)`** 通过且全部满足 `te_kinds == ['sharp_te']`（`8°` 下 `4/6` 通过，`2/6` 在翼下发动机挂架凹角出现二次 Kutta 负支根）。本机 30 个受影响模块非宏观回归测试 **`286/286`** 通过（1 跳过），白盒物理审计 **`7/7`** 通过。

### Track 2：白盒自由尾迹求解器
- **里程碑与基准**：`P1-1~P1-5`（含 BWB 6,028 面 8/12/16° `3/3`）与 `P2-AMR` 已验收（详见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。自由尾迹显式保留 `wake_collision_mode="deflect"`（`freestream_wake`）初值避障，不混用 Track 1 的 `W1` 软核弱源算子。原六构型 `engineering` −5°~20° 为 **`48/48`**（CUDA `110.31 s`）；`v13` 13 族基准 **`92/182 (50.55%)`**（`1–2` 组 `59/84`, `3+` 组 `33/98`, 单调性 `26/26`, 中位 `24.65 s`）。混合近场+远场涡丝模式（`near_wake_mode`）与 `squire_diffusion` 保留为显式 opt-in 实验开关（默认关闭）。

### 独立 P3 神经模块、采样与本地 `S-A RANS/` 数据
- **共享五折与权重状态**：单一远端工作树 `.58:/mnt/sda/zyx/Dpanel` 已同步 `v22 + W1 + F2`。`public_cv5` 已冻结公开 5 库 `16,747` 候选 / `2,175` 实体，整折 `v5` 制标与重训**待用户确认后启动**（`.58` 当前仍无兼容 `v5` 的已训练 RANS 修正头权重）。历史 `v3-Sat` 五折与 `v4 fold_0` 对照见 [models/rans_head/experiment_records.md](models/rans_head/experiment_records.md)。
- **DPanel 代理采点与 `S-A RANS/`**：`freeass_balanced_sobol_v1` 已冻结 120 架 / 720 工况计划（见 [models/panel_surrogate/experiment_records.md](models/panel_surrogate/experiment_records.md)），待按新 `v22 + W1` 基线批量生产。本地 `S-A RANS/` `manifest_100_cases.json`（25 架 × 4 角）不计入公开五折 `public_cv5`。

## 当前阻塞与未解决问题

1. **Track 1 尾迹与网格的四个明确边界（批产前优先厘清）**：
   - **单层弱源耦合与无约束壁面底板判据错配**：碰撞/机身支割线条带启用 Green 单层弥散涡源 $S_{\mathrm{weak}}(\mathbf{V}_{\mathrm{wall}}\cdot\mathbf{n})$ 后，物理场已消除穿体奇异（如 `.58` `cocoa_2335_r8` `minCp = -3.66`、`pressure_rms = 1.35e-9`、相对真实 RANS `Cp` RMSE `0.1562` 优于 6 排直解析的 `0.1654`），但非偶极弱源项使有升力解的壁面残差高于无约束底板（`wall_over_floor ≈ 6.3`），导致高斯-牛顿收敛变慢并在 `max_nfev` 处被旧判据 `wall_rms <= 1.05 * wall_floor` 误拒（`1/14`）。
   - **三维挂架/翼身凹角高迎角二次 Kutta 负支根**：平方速度方程 $v_{\mathrm{top}}^2 = v_{\mathrm{bot}}^2$ 存在正反流双根，`.58` 已缓存 6 架 `COCOANet` 在 `0°/4°` 下 `12/12` 全过，但在 `8°` 下有 `2/6` 在翼下发动机挂架 1 边缺口邻站滑入反向负环量支（如 `cocoa_1606 8°`）。
   - **`v5` 尾迹特征的两个物理近似缺口与多翼监督分布**：单排领口 + 半无限弥散闭合在无遮挡区与全长解析尾迹机器精度等价（`< 1e-11`），在串列碰撞区直接于 `Cp_panel` 内保留了自由尾迹下洗减升量的 `~88%`（弥散核 $\sigma_{\mathrm{far}} \le 0.16 c$ 在近距擦掠区削弱约 `12%–15%` 下洗峰值）；`v5` 现有 `w_wake_cross_n` 仅算无机身桥接的 Biot–Savart 法向洗流，既缺少对称黏性动压亏损（尾迹阴影走廊距离）指标，又在省略 `root_bridge` 时削弱了中线尾翼洗流提示，且公开五库中仅 `COCOANet` 含跨部件干扰监督。
   - **超密原始 `COCOANet` STL 超 4,000 面二次缩放重试非流形边**：部分未清洗 `COCOANet` 原始 STL（如 `cocoa_2337`、`cocoa_728`）首轮 Gmsh 略超 `4,000` 面触发尺寸场缩放重试时，在 `_polish_contour_slivers -> _finish_half` 抛出 `Non-manifold surface edge`。
2. **`.58` 缺少 `v5` 现役权重与整折制标暂缓**：按当前节奏暂不急跑 `public_cv5` / `freeass_balanced_sobol_v1` 批量制标，待上述收敛判据、凹角正支保护、4000 面重试稳健性及 `v5` 尾迹特征小样本消融确认后再启动整折生产。
3. **Track 2 多翼自由尾迹碰壁与推进**：双尾撑大迎角推移及 `3–6` 组强干扰/近距斜撑构型的自由尾迹收敛率（`33/98`）仍待专门攻坚。
4. **本地 `S-A RANS/` 与外部验证遗留**：`A04 2°` 开桨与 `D01 0°/5.5°` 最终窗口失败待复查；后置/串列作动盘缺外部风洞/CFD 参照；`P2-2` 10k+ 规模扩展暂缓；`P2-3` 可微优化闭环待推进。

## 下一步优先级

1. **批产前白盒与网格边界收口（不加经验补丁）**：① 修正带单层弱源耦合（`W1` / 作动盘）时的压力 Kutta 非零残差最小二乘二阶收敛与有约束壁面底板判据；② 为三维挂架/翼身凹角处的平方速度压力 Kutta 增加带符号流向速度正支约束，消除高迎角负环量伪根；③ 修复 `contour_skin` 超 `4,000` 面二次缩放重试时的非流形边（`cocoa_2337` / `cocoa_728`）。
2. **小样本 `F_a` 尾迹信息可学习性受控消融（在跑全量数据前先做小步证伪）**：在 `COCOANet` 翼身尾子集（及可选本地多翼 `S-A RANS/` 留出构型）上冻结同一套表面网格，定量对比 ① 不含尾迹提示、② 现役 `v5` 法向洗流提示、③ 补齐机身支割线环量连续性（或无旋尾迹走廊邻近度）后的未见整机 $C_p$ / 载荷预测收益，实测有稳定增益再定型特征。
3. **整折制标与训练（待 1–2 步验收并经用户确认后启动）**：在 `.58` 双 RTX PRO 6000 上运行 `public_cv5` 固定尾迹制标、修正头 $F_a$ 五折训练及 `freeass_balanced_sobol_v1` 快代理 $\hat{F}_p$ 训练，刷新 Web 推理权重。
4. Track 2 自由尾迹近远场保守交接与本地 `S-A RANS/` `A04`/`D01` 窗口复查（见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。

## 文档入口

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | **Track 1 / Track 2 与独立 P3 模块唯一定义表**及文档索引 |
| [AGENTS.md](AGENTS.md) / [GEMINI.md](GEMINI.md) | 协作环境规范、工程约束 / Gemini 专用校准与[研发判断与自我审查原则](GEMINI.md#研发判断与自我审查原则) |
| [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) / [docs/ROADMAP_P3_NEURAL.md](docs/ROADMAP_P3_NEURAL.md) | Track 2 与白盒收口清单 / 独立 P3 神经模块路线图 |
| [docs/MODEL.md](docs/MODEL.md) · [NUMERICS.md](docs/NUMERICS.md) · [INTERFACE.md](docs/INTERFACE.md) · [VALIDATION.md](docs/VALIDATION.md) | 数学模型、数值实现、接口契约与验证手册 |
| [models/README.md](models/README.md) · [tools/web/README.md](tools/web/README.md) · [S-A RANS/README.md](S-A%20RANS/README.md) | 模型产物库、Web 工作台与本地多翼 CFD 管线 |
