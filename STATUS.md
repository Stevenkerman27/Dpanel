# 项目状态

更新：2026-12-30（分支：`master`，唯一状态入口；历史演变见 `git log`）。

**主线与基线口径（唯一定义表见 [docs/README.md](docs/README.md)）**：
- **Track 1（白盒固定尾迹）**：默认主线，也是**唯一锁定的 P3 训练与制标物理基线**（拒收自由尾迹分片、旧贴盘分片与来源不明权重）。
- **Track 2（白盒自由尾迹）**：独立白盒研发（按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 推进），不用于 P3 制标。
- **独立神经模块（`panel/neural/`）**：不属于 Track 1/2 本体，唯一现役特征契约 **`feature_version = "v5"`（`FEATURE_SCHEMA_V5`，`(16, 15, 3)`，`PanelOutlet` 5 通道 `(cp, u_e, phi)`）**。原文档偶见的 `Track 3` 编号已取消（本地多翼 CFD 工具统一称 `S-A RANS/`）。
- **范围冻结与单一环境**：见 [AGENTS.md](AGENTS.md)。

## 当前能力快照

### Track 1：白盒固定尾迹求解器与软核弱穿透耦合（W1）
- **核心算子根因提速与非结构延迟回归门禁（`c054f64`，FP64 零漂移）**：针对 `2,600–3,800` 面非结构蒙皮暴露的三处复杂度反模式完成无损优化（不改求解配置/容差）：① `TorchStructuredPressureKutta` 预计算 `TorchPressureModel` 的固定 $6p$ 维白化速度子空间 QR 并将 `<=256` 小矩阵 SVD 路由至 CPU ATen（避开 cuSOLVER `62 ms`/次发射延迟）；② `_solid_angle_winding_number` 与 `_closest_points_on_triangles` 在大批量下切换至 FP64 分块 Torch 计算；③ `wake_wall_attachments` 向量化平面距预筛 + `w1_strands` 冻结单排领口静态审计复用。`.58` GPU 0 实测（`max |ΔCp| = 3.3e-10`, `|ΔCL| = 1.5e-13`）：`cocoa_34_r5`（3,769 面）Track 1 冷启动 **`46.30 → 7.11 s`（6.5×）**，`cocoa_811_r9`（2,604 面）Track 1 `raw.sample + _solve` **`6.17 s`**（其中 `.vtp` 投影 `3.54 s`、`build+fixed` `2.63 s`；单次含预测冷启偶现 `29.3 s` 未追因），Track 2 `w1_strands`（25 步）**`241.32 → 30.67 s`冷 / `24.04 s`热（7.9×）**；已固化 [test_solver_latency_budget.py](test/test_solver_latency_budget.py)（本机 `RTX 5060` 3,368 面 `canard_layout`：`build 0.89 s`、`T1 6.91 s`、`T2(3步) 8.87 s`）。
- **基础与加速已闭环**：P1 Galerkin 弱壁面、`pressure` Kutta（无平方 R-SVD 缩放）、`area` 后缘恢复、3D Göthert 亚声速压缩性（$M \in [0, 0.7]$）、精确多翼 Trefftz `CDi`、`P2-Polar` 扫角复用（`10.14×`：`3.0495 → 0.3007 s`）与物理审计 #1–#8（`7/7`，见 [verification/panel_physics/README.md](verification/panel_physics/README.md)）。RTX PRO 6000（2 线程）GPU-First + 融合 Triton FP64 前/反向核：CRM `check` 6,664 面极曲线 `3.808 → 0.825 s`（`4.62×`），CRM `design` 3,236 面 `frozen_grad 44.977 → 0.844 s`（`53.3×`）、`face_sens 82.655 → 1.096 s`（`75.4×`）。
- **单排近后缘解析领口 + 无网格半无限精确/弥散混合闭合（`W1`, `wake_collision_mode="soft_core_w1"`）**：将每个升力组的物理尾迹网格收缩为紧贴真实锐后缘（`sharp_te`）的**单排短解析 P1 偶极领口**（`~0.11–0.18 c`），下游改为无网格半无限 $C^2$ 混合闭合：无遮挡条带直接在算子层装配虚拟解析远场偶极（与原全长解析尾迹在载荷、$C_p$、`v5` 特征及冻结尾迹伴随上保持 `< 1e-12` 机器精度等价），擦碰/穿体条带平滑过渡为自封闭 Stokes 半无限弥散涡片（$\sigma_{\mathrm{far}} \le 0.16 c$）+ Green 单层弱源耦合 $S_{\mathrm{weak}}(\mathbf{V}_{\mathrm{wall}}\cdot\mathbf{n})$；配合避开背鳍的最短机身贯通切口、三维翼身/挂架 T 型交界角点同段常值环量贯通豁免，以及 `wake_display` 分离隐藏零涡量光滑机身支割线（`root_bridge`），彻底消除了光滑机身上的伪后缘/伸出尾迹与交界处 Kutta 尖峰（`cocoa_1606` `minCp` 从 `-26.42` 降至 `-2.82`，显示尾迹面从 `3,192` 降至 `234`）。本机 `2` 架真实 `COCOANet` + `cases/freeass_showcase` 全部 `13` 族复杂多翼构型 **`15/15 (100%)`** 一次性通过准入与高分辨率近景核查（`te_kinds == ['sharp_te']`，光滑机身零伪后缘零尾迹片）。
- **不可压先验（`panel_mach = 0.0`）、Option 1 三项根因收口与 160 例跨七库偏差审计**：已落地白化 Levenberg–Marquardt Kutta 阻尼 + 驻点门控 `ftol/xtol`、带符号流向动能正支 Kutta（`forward_branch=True`，消除挂架凹角高迎角倒流伪根，`cocoa_1606 8°` `minCp -105.2 → -5.61`）及 `contour_skin` 4,000 面原生预算按比例重缩放（`6fbb187`，`.58` 七库 14 例端到端复验 `14/14 (100%)` 全过，`cocoa_2337`/`728` 26.7 万面原始 STL 一次通过）。在 `.58` GPU 1 按 `seed=42` 零预筛抽取 **160 例跨七库过拟合集**（`COCOANet` 25 架×4 工况 = 100 例 + 其余 6 库各 10 例，[`study_overfit_optA.py`](tools/neural/study_overfit_optA.py)）：**建网 `160/160 (100%)` 零失败**，严格 L1 求解准入 **`151/160 (94.38%)`**（6 单翼/BWB 库 `59/60`，`COCOANet` `92/100`）；`COCOANet` 25 架整机 **`65/65 (100%)`** 迎角步对保持 $\Delta C_L/\Delta\alpha > 0$ 且与 RANS 同号，七库 $C_L$ 相关系数 $r=0.925\text{–}0.996$，**`150/151 (99.3%)`** 满足 $C_{D,\mathrm{RANS}} > C_{D_i,\mathrm{Trefftz}}$，`COCOANet` 后 40% 尾迹冲刷走廊区白盒 `Cp` RMSE 仅 **`0.2246`**、`minCp = -21.44`（零尾迹穿体尖峰）。
- **紧凑直尾段与推进器作动盘（Conway 1995 闭式解）**：无碰壁直尾段合并三例 BWB + 双翼 6° 最大 `v5` 差 `~5e−10`、载荷差 `<1e−13`；24c 解析延伸核对势相对差 `≤1.1e−13`。滑流面平均作动盘在半模直翼 8 位置 × 4 展向网格 × 无盘/单向/双向 **`96/96`** 通过（带盘当前限 `M=0`，后置/串列缺外部验证）。

### 统一纯几何表面网格（`v22`）与 Web 工作台
- **纯几何六向特征图表面网格器（Gmsh 5.0.0，`rans_smoothing_v22` / `gmsh5_contour_unified_v22`）**：零数据集标签、零 CAD 零件元数据，统一输出 `y >= 0` 开边界水密半模（上限 `4,000` 面），引入量化质量门禁 `G1–G5`（拓扑/零自交/`|V/V_ref-1|<3%`、单元质量 `p95_ar <= 2.35 / max_ar <= 10`、前缘曲率加密与亚面元薄钝后缘收缩 `t_TE <= min(0.45h, 0.025c)`、分层射线内腔粗化、1000× 尺度与乱序严格不变）。本机 **13 族 `freeAss` + 随机多翼 + 3 几何标模 `17/17 (100%)`** 一次性通过 `G1–G5` 并完成高分辨率特写核查（此前自交或体积拒收的鸭翼、T 尾、双尾撑全部达标）；超密 STL（`>26k` 面）增设快速拓扑保真预简化与超预算按比例重缩放。
- **Web 实时入口与 `.58` 七库端到端复验**：`.58` GPU 1 上按新单排领口 + 半无限精确/弥散闭合基线复跑 7 大公开 RANS 数据集（`BlendedNet`、`COCOANet`、`Double-Delta`、`OptiWing3D`、`MF-VortexNet`、`UAV-AID`、`PROWIM`，各抽 2 种子共 14 例）：**`13/14`** 一次性通过（其余 6 库 `12/12` + `cocoa_115_r8` 全过；唯 `cocoa_2335_r8` 物理场已从无软核 `minCp = -61.8` 平滑至 `minCp = -3.66`、`CL = 0.3337`、`pressure_rms = 1.35e-9`，但因单层弱源耦合抬高壁面底板 `wall_over_floor = 6.3` 在 `max_nfev` 停于 `gradient_relative = 1.2e-5 > 1e-6`）；已缓存 `6` 架 `COCOANet` 整机在 `0°/4°` 下 **`12/12 (100%)`** 通过且全部满足 `te_kinds == ['sharp_te']`（`8°` 下 `4/6` 通过，`2/6` 在翼下发动机挂架凹角出现二次 Kutta 负支根）。本机 30 个受影响模块非宏观回归测试 **`286/286`** 通过（1 跳过），白盒物理审计 **`7/7`** 通过。

### Track 2：白盒自由尾迹求解器
- **里程碑与基准**：`P1-1~P1-5`（含 BWB 6,028 面 8/12/16° `3/3`）与 `P2-AMR` 已验收（详见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。自由尾迹显式保留 `wake_collision_mode="deflect"`（`freestream_wake`）初值避障，不混用 Track 1 的 `W1` 软核弱源算子。原六构型 `engineering` −5°~20° 为 **`48/48`**（CUDA `110.31 s`）；`v13` 13 族基准 **`92/182 (50.55%)`**（`1–2` 组 `59/84`, `3+` 组 `33/98`, 单调性 `26/26`, 中位 `24.65 s`）。混合近场+远场涡丝模式（`near_wake_mode`）与 `squire_diffusion` 保留为显式 opt-in 实验开关（默认关闭）。
- **DRY `near_wake_mode="w1_strands"` + Uhlman BIE 压力恢复升级与 20 几何 × 3 迎角对照（`runs/verification/track2_w1_strands_multigeom.json`）**：冻结单排 `W1` 领口，下游改为无横向连边的一维流线涡丝对流，复用共享 `couple_rotational_wake_basis_to_ops`（静态壁面单层源矩阵 `base_ops["_S_wall_cache"]` 缓存使弱源耦合 `<1 ms/步`）、Morino 机身内部解析隔膜 `potential_diaphragm_strip_mask`（`wall_contact_intervals ± 1` + `2e-4 c_num` 紧交界核，干净概念机与全长解析尾迹 `CL` 差 `0.17%–1.32%`；顺带定位 Track 1 `W1` 同理可将 `crm 6°` 固定 `CL` 从 `0.3089 → 0.4323`）以及闭式 Uhlman 有旋 Bernoulli BIE 压力修正 $\Delta C_{p,\mathrm{Uhlman}}=2H/U_\infty^2$。在**完全不改严苛 L1 接触门禁**下，20 几何 × 3 迎角（`0°/6°/12°` = 60 例）对比旧版 `free_full_sheet`：总收敛率 **`27/60 (45.0%, 中位 14.54s, 总 1,303.9s) → 46/60 (76.7%, 中位 5.47s, 总 556.9s)`**（`20/20` 升力单调，冻结领口漂移 `0.0`，配对 `dCL_mae = 0.0096`）；**Suite A（7 概念机含撞体）`15/21 (71.4%) → 21/21 (100.0%, 中位 0.45s, dCL = 0.0057)`**；**`1–2` 组尾迹构型 `21/39 (53.8%) → 36/39 (92.3%, 中位 1.12s)`**；**`3+` 组 `6/21 (28.6%) → 10/21 (47.6%)`**。诚实拆解未过 `14/60`：其中 `7/14`（`canard_layout`、`strut_braced_multi_prop`、`three_surface_layout 12°`）残差已达机器精度 `2e-12..3.5e-9` 且 `violations_count=0`，仅被不可动的冻结领口初始静态 `pre_existing` 机身桥接触拦截（`task-4194` 已确认）；另 `7/14` 为 `3–5` 组多尾迹近距极限环（`map_rms = 0.02–0.19`）。

### 独立 P3 神经模块、采样与本地 `S-A RANS/` 数据
- **`2×`（320 候选 / 303 L1 / 285 精确 VJP）跨七库过拟合与 5-Fold 未见几何扩展消融已完成（`20261230_overfit_optA_320_v5`）**：前置修复折角主翼误桥接、`Double-Delta` 上下皮层 `sanitize_aero_component_id`、VJP 显存爆炸（`88.9 GB → 7.1–15.5 GB`）与静态 `DerivedPanelFeatures` 缓存（`22s → 3.4s/ep`）。建网 `316/320 (98.8%)`、严格 L1 准入 `303/320 (94.7%)`、精确 3-RHS VJP `285` 例（详见 [models/rans_head/experiment_records.md](models/rans_head/experiment_records.md) 与 [models/panel_surrogate/experiment_records.md](models/panel_surrogate/experiment_records.md)）。
  - **过拟合容量（Stage A，`is_oof=False`）**：Exact $F_a$ (`h1=0`, 250 ep) `CL=0.0129 / CD=13.16 cts (P95 39.16, 基线 225.1) / CMy=0.0235 / Cp=0.0998 (COCOANet 尾迹走廊 0.2949→0.0882) / taps=0.1145`；`h1=1` (180 ep) `CL=0.0218 / CD=25.46 cts / Cp=0.1418`。3 层代理 $\hat{F}_p$（`w128, l3, 413k` + 350 ep VJP + 50 ep 冻结 $F_a$ swap）达 `CL=0.0223 / CDp=20.09 cts / vjp_cos=0.660/0.731/0.644`（6 个单翼/BWB/三角翼库 `0.80–0.98`，50 架异构 `COCOANet` `0.485/0.612/0.459`），Fast Mode `CL=0.0230 / CD=30.00 cts / Cp=0.1392 (wake=0.1016)`。
  - **5-Fold 严格未见几何缩放（Stage B，`1× 151 → 2× 303`、`25 → 49` 架未见 `COCOANet`，`runs/studies/overfit_optA_320_v5/wake_feature_ablation_oof5.json`）**：`v5_current_h1_0` 全七库 `CD: 87.6→59.8 cts (-32%), Cp: 0.1661→0.1378`、未见 `COCOANet` `CD: 69.2→49.3 cts (-29%, P95 150.3), Cp: 0.1550→0.1300, wake_Cp: 0.1275→0.1121`、其余 6 库 `CD: 116.4→76.0 cts (-35%)`；`v5_current_h1_1` 未见 `COCOANet` `CL: 0.0583→0.0474, CD: 71.6→54.7 cts (-24%), CMy: 0.1305→0.1036, Cp: 0.1699→0.1483`。**`15` 通道 `v5_uhlman_corridor` 在未见表面场与尾迹走廊 `Cp` 上全场最优**（`h1=0`: `Cp=0.1278, wake=0.1078`; `h1=1`: `Cp=0.1458, wake=0.1320, 30/49 架胜出`），但积分总阻 `CD` 略逊 `13` 通道（`h1=0`: `55.0 vs 49.3 cts`；`h1=1`: `59.9 vs 54.7 cts`）。原折角主翼离群机 `cocoa_70/113/56` 已彻底退出 Worst-5。未见 $\hat{F}_p$ `COCOANet` 无黏 `CDp: 81.4→54.5 cts (-33%), CL: 0.0970→0.0616 (-36%)`（`Fast_Cascade` 全七库 `CD: 151.6→129.2 cts`，确证快代理需依赖全量数千几何库）。
- **跨七库 151 例过拟合与 5-Fold 未见几何尾迹/Uhlman 消融检验已闭环（`20261229_overfit_optA_v5`）**：
  - **过拟合容量（`is_oof=False`）**：生产规模修正头 $F_a$（`hybrid_k3, width=64, 82k` 参数）全集 151 例过拟合至 `CL = 0.0134`、`CD = 14.93 cts`（`P95 45.4 cts`）、`CMy = 0.0245`、`Cp = 0.1109`（`COCOANet` 后 40% 尾迹走廊 `Cp: 0.2246 → 0.0976`）；3 层面板代理 $\hat{F}_p$（`width=128, layers=3, 412k`）+ 45 轮 `swap=0.50` 达 `Fast Mode CD = 29.96 cts`。
  - **5-Fold 严格未见几何消融（[`ablate_wake_features_cv5.py`](tools/neural/ablate_wake_features_cv5.py)，`runs/studies/overfit_optA_v5/wake_feature_ablation_oof5.json`）**：① 白盒 `W1` 面元场相对无面元纯几何基线（`direct_no_panel`）将 25 架未见 `COCOANet` 飞机的 `CL` MAE 从 `0.1374` 压至 `0.0583–0.0589`、`CD` 从 `107.0` 压至 `64.0–71.6 cts`、`Cp` 从 `0.3171` 压至 `0.1646`；② 补入 2 通道定常偏转尾迹走廊特征 **`v5_uhlman_corridor`**（Uhlman 有旋总水头跃变 $\propto \Gamma^2/(d_\perp^2+\sigma_u^2)$ + Schlichting 黏性尾迹动压亏损走廊）在 **5/5 折** 未见飞机尾迹走廊 `Cp` RMSE 上全胜现役 `v5`（`best_val`: `0.1504 → 0.1347`、`20/25` 架胜出、`CD: 71.6 → 64.0 cts`、其余 6 库 `CD: 119.2 → 107.6 cts`；末轮无选模偏置 `wake Cp: 0.1395 → 0.1340`、`18/25` 架胜出）；③ **成功提前暴露三项真问题**：`cocoa_70`/`cocoa_113` 折角主翼锐后缘分段断裂触发外翼内端点误连 `y=0` 跨翼面根桥（`cocoa_70_r4` `minCp_p = -449.71` 贴 `500` 上限漏入且吃掉半数升力），以及仅 20 架训练飞机下纯几何代理 $\hat{F}_p$ 在未见复杂整机上退化至 `Cp = 0.369 / Fast CD = 127.6 cts`（详见 [models/rans_head/experiment_records.md](models/rans_head/experiment_records.md)）。
- **`W1` 冻结尾迹 3-RHS 批量精确伴随 VJP 已修复加速（`0423150`, `93ca19e`）**：新增分块单层源算子批量 VJP `batched_weak_source_vjp` + `(A, W_clean, W_soft)` 缓存复用，以及惰性 2 步弦切压强流形收缩 + Moré–Sorensen 单负特征值鞍点逃逸（不放宽 `1e-8` 定常门限）；本地 49 项单测全绿，`.58` GPU 1 多部件 `COCOANet` 整机 3-RHS VJP 由 `57s` 报错压缩至 **`8.1–12.5s` 收敛**，`cocoa_2335_r8` 实机中心有限差分相对误差 **`4.41e-7`（余弦 `1.00000000`）**。
- **共享五折与批产待启动项**：单一远端工作树 `.58:/mnt/sda/zyx/Dpanel` 已同步最新代码。`public_cv5`（`16,747` 候选 / `2,175` 实体）全量制标在修复折角主翼跨翼误桥接并确认特征契约升级后启动。

## 当前阻塞与未解决问题

1. **全量 `public_cv5`（`16,747` 例）启动前两项待拍板配置（原折角误桥接与 VJP 显存爆炸均已修复）**：
   - **Track 1 `W1` 是否同步开启 `bridge ± 1` 机身内部势隔膜修正**：Track 2 验证 `w_hit[bridge ± 1] = 0` 可消除穿机身闭合隔膜被替换为外部弱源导致的升力损失（翼身组合体 `crm 6°` 固定 `CL: 0.3089 → 0.4323` vs 解析 `0.4288`），待用户确认是否在全量制标前同步打开到 `prepare_w1_fixed_wake`。
   - **生产特征契约与 $H^1$ 正则权重**：`15` 通道 `v5_uhlman_corridor` 在未见表面与尾迹走廊 `Cp` 最优（`0.1278 / 0.1078`），`13` 通道 `v5` 在 `2×` 积分 `CD` 更稳（`49.3 vs 55.0 cts`），待拍板是否保留 `15` 通道落盘并调低 `h1_weight`（`0.0–0.2`）。
2. **小样本快代理 $\hat{F}_p$ 需全量数据放大**：仅 ~40 架训练整机下未见 `Fast_Cascade CD = 129.2 cts`，须启动全量 `public_cv5` + `freeass_balanced_sobol_v1`（已修通 `W1` 3-RHS VJP，峰值显存 `7.1–15.5 GB`）后方可投入生成器快模式。
3. **Track 2 多翼自由尾迹剩余瓶颈**：`3+` 组强干扰构型 `w1_strands` 严格收敛率为 `10/21`（7 例 `3–5` 组极限环），另有 `7/60` 例被冻结领口初始静态机身桥 `pre_existing` 接触拦截（物理残差已达 `2e-12..3.5e-9`）。
4. **本地 `S-A RANS/` 与外部验证遗留**：`A04 2°` 开桨与 `D01 0°/5.5°` 最终窗口失败待复查；后置/串列作动盘缺外部风洞/CFD 参照；`P2-2` 10k+ 规模扩展暂缓；`P2-3` 可微优化闭环待推进。

## 下一步优先级

1. **按用户拍板锁定 Track 1 `W1` 机身内部隔膜开关与 `v5` 特征/正则配置**（若开启隔膜，先在 303 例快筛复验无副作用）。
2. **启动 `.58` 双 GPU 全量 `public_cv5`（含 `--compute-vjp`）五折制标与 $F_a / \hat{F}_p$ 正式训练**：同步产出带精确 `W1` 3-RHS VJP 的一鱼两吃分片（小样本特征消融默认传 `--surrogate-epochs 0` 以免额外耗费 5 折 VJP 代理重训时间）。
3. Track 2 `w1_strands` 冻结领口静态预接触审计边界评估、多尾迹 `3–5` 组松弛阻尼改进与本地 `S-A RANS/` `A04`/`D01` 窗口复查（见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。

## 文档入口

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | **Track 1 / Track 2 与独立 P3 模块唯一定义表**及文档索引 |
| [AGENTS.md](AGENTS.md) / [GEMINI.md](GEMINI.md) | 协作环境规范、工程约束 / Gemini 专用校准与[研发判断与自我审查原则](GEMINI.md#研发判断与自我审查原则) |
| [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) / [docs/ROADMAP_P3_NEURAL.md](docs/ROADMAP_P3_NEURAL.md) | Track 2 与白盒收口清单 / 独立 P3 神经模块路线图 |
| [docs/MODEL.md](docs/MODEL.md) · [NUMERICS.md](docs/NUMERICS.md) · [INTERFACE.md](docs/INTERFACE.md) · [VALIDATION.md](docs/VALIDATION.md) | 数学模型、数值实现、接口契约与验证手册 |
| [models/README.md](models/README.md) · [tools/web/README.md](tools/web/README.md) · [S-A RANS/README.md](S-A%20RANS/README.md) | 模型产物库、Web 工作台与本地多翼 CFD 管线 |
