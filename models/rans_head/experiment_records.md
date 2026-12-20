# Panel → RANS 修正头（$F_a$）实验记录

更新：2026-12-20。本目录存放 `AphynityCorrectionNet` 与对照基线 `DirectAeroNet` 的所有训练实验权重（`best.pt`）、指标（`metrics.json`）、日志（`train.log`）与可视化图表（`*.png`）。

## 当前正式选型（Stage B 统一五折交叉验证已锁定）

- **正式修正头主干（Route C `features_v3`）**：`Arm B (hybrid_k3)` + **v3 零侧滑 24 通道正交物理特征**（Drela 正交切向架 + 折痕解耦曲率 + `dx_mid` + `psi_sonic` + `xi_stag_hat` + 2ch 内蕴摩阻 + FiLM 条件，`width=96, edge_width=24, heads=4, layers=2, slices=[16, 8]`，`170,436` 参数，FP32）。
- **适用范围与科学边界**：统一 5 折交叉验证（`12,290` 洁净亚声速 L1 算例 / `2,165` 几何实体，4 大 RANS 数据集全量池化）中，`Route C v3` 在载荷、表面场中位数、测压孔、`PROWIM` 零样本升力及跨音速激波/OOD 护栏上全面优于 `Route C v2` 与纯黑盒 `Route A v3`；**待 Stage C 改进**：尖锐前缘 `double_delta` 大迎角（18°–19°）无粘 `|Cp_panel|=265..469` 尖峰在 `fold_4` 漏过 Kirchhoff `alpha_cp` 导致 `mean Cp_rmse` 偏高（中位 `0.0653` 不受影响），以及默认 5% 分位马氏 OOD 尾部召回率（`8.57%`）偏低。
- **20261219_coverage_review**：只读历史 BlendedNet A/C/D1 冻结权重，复现固定尾迹失败准入、缓存、测点和串列翼部件问题（见[复审](../../verification/neural/README.md)）。

---

## 实验总览

[20261218_pilot_audit](../../verification/neural/README.md)：复核第 197 轮修正头与第 498 轮代理。真实出口修正改善未见构型阻力但升力、力矩退化；原 Phase 0 计时只测随机面心。下表均为历史同集拟合。

| 实验目录 | 数据与划分 | 对比变体（`best.pt`） | 关键指标 | 结论与主要发现 |
|---|---|---|---|---|
| [`20261220_features_v3_cv5`](20261220_features_v3_cv5/) | 统一五折库 `unified_cv5_manifest.json`（`12,290` L1 / `2,165` 几何：BlendedNet `8,543` + Double-Delta `2,335` + OptiWing3D `804` + MF-VortexNet `608`；`fp=e9cef768020084ea`, `split=00620dae7f7da386`；外部零样本 `PROWIM n=86` + 跨音速激波审计 `754/755`） | `route_a_v3`（直出黑盒 `153.8k`）<br>`route_c_v2`（APHYNITY `v2` 消融 `171.3k`）<br>**`route_c_v3`（Exact APHYNITY `v3`, `170.4k`）**<br>**`route_c_v3_fast`（Route D1-Swap 快模式，零运行时 DPanel）** | **5 折 OOF（CL / CD / P95 / CMy / Cp mean(med) / Cf / taps）**：<br>`route_a_v3`：`0.00762±0.00067 / 19.04±1.44 / 73.2 / 0.00565 / 0.0725(0.0614) / 0.00038 / 0.0875`<br>`route_c_v2`：`0.00531±0.00063 / 14.11±1.40 / 54.6 / 0.00409 / 0.1397(0.0672) / 0.00038 / 0.0800`<br>**`route_c_v3`：`0.00524±0.00068 / 14.06±1.08 / 53.1 / 0.00382 / 0.0905(0.0643) / 0.00037 / 0.0772`**<br>**`route_c_v3_fast`：`0.00643±0.00064 / 15.56±1.18 / 58.8 / 0.00469 / 0.0803(0.0654) / 0.00038 / 0.0846`** | ① `features_v3` 正交性通过（`max|r|=0.7540`, `max_VIF=6.735`）；<br>② `route_c_v3` 较 `route_a_v3` 降 `CL -31.2% / CD -26.2% / CMy -32.4% / taps -11.7%`，且快模式 `D1-Swap` 全 5 折无尖峰全面胜 `route_a_v3`；<br>③ `route_c_v3` 较 `v2` 在 **4/5 折**上抑制了 `double_delta` 无粘尖峰（`mean Cp 0.1397 → 0.0905`, `P95 0.644 → 0.273`）；<br>④ 跨音速激波告警 `754/755` 上 `route_c_v3` 联合召回 **`100.00%`**（亚声速附着误报 `0.00%` / OOD 误报 `0.60%`）；<br>⑤ 零样本 `PROWIM` 上 `route_c_v3` 将 `CL MAE` 由 `0.0732` 降至 **`0.0410±0.0083`**（阻力含自由转捩/翼尖安装正偏置 `252.2 cts`）。图表：[oof](20261220_features_v3_cv5/fig_cv5_oof_comparison.png)、[by_ds](20261220_features_v3_cv5/fig_cv5_by_dataset_cd.png)、[surfaces](20261220_features_v3_cv5/fig_cv5_unseen_surfaces.png)、[polars](20261220_features_v3_cv5/fig_cv5_unseen_polars.png)、[orth](20261220_features_v3_cv5/fig_feature_orthogonality_v3.png)。 |
| [`20261219_stage3_130g`](20261219_stage3_130g/) | BlendedNet `train` 前 130 构型（129 有效 / `1,065` 严格 L1 自由尾迹算例，**锁定 `99 train (813) / 30 val (252)` 跨构型盲测**，hash `f4a7e4b7d6c1b2c1`，零碰 `test`） | `physics`（纯自由尾迹+平板 $C_f$）<br>`route_a`（直出 RANS, 152k, 双种子）<br>**`route_c`（自由尾迹+`hybrid_k3` $F_a$, 82k, 双种子）**<br>`route_c_{no_token,cf_only,cp_only,additive,noh1,hetero}`<br>**`route_d1_{base,swap}`**（快级联）<br>`route_d2_{distill,grad}`（单网蒸馏） | **Val 30 构型总误差（CL / CD / P95 / CMy）**：<br>`physics`：`0.0312 / 149.9 / 494.1 / 0.0124`<br>`route_a`：`0.0083 / 20.0 / 70.7 / 0.0035`<br>**`route_c`：`0.0060 (s43:0.0057) / 15.3 (15.2) / 59.7 (57.1) / 0.0025 (0.0023)`**<br>`route_c_no_token`：`0.0073 / 16.5 / 61.2 / 0.0030`<br>`route_c_additive`：`0.0062 / 16.8 / 66.3 / 0.0025`<br>`route_c_noh1`：`0.0055 / 16.2 / 58.9 / 0.0022`（`Cp=0.0688, Cf=0.00066`）<br>`route_c_hetero`：`0.0064 / 16.8 / 69.6 / 0.0027`（50% 缺表面）<br>**`route_d1_swap`：`0.0074 / 15.3 / 57.3 / 0.0030`**<br>`route_d2_distill/grad`：`0.0082–0.0083 / 19.1–18.3 / 72.5–78.4 / 0.0034` | ① **物理先验决定性胜出**：Route C 成对胜 Route A `77%/77%/80%`，附着区 `CL=0.0019` 优于纯物理 `0.0028` 与 Route A `0.0040`；<br>② **异构虚拟传感器成立**：剥离 50% 构型表面场仍全面击败 100% 致密 Route A；<br>③ **网格不变性差距 12×–14×**（`Tess_W=25→33`：`Route C 0.55 / D1-Swap 1.75` vs `Route A 20.77 / D2 24.22 cts`）；<br>④ **OOD 风险分离**：物理 OOD 识别 `2.8×–3.5×` 高误差样本，几何直出 OOD 反向失效；<br>⑤ **Tier 2 真实 OpenVSP 设计模式导数**：`D1-Swap` `dCL/dCD/dCMy cos = 0.854 / 0.903 / 0.997` 远胜 `Route A (0.640 / 0.775)` 与 `D2 (0.744–0.756 / 0.465–0.682)`。图表：[route_comparison](20261219_stage3_130g/stage3_route_comparison.png)、[regime](20261219_stage3_130g/stage3_regime_breakdown.png)、[tier2_grad](20261219_stage3_130g/stage3_tier2_gradients.png)。 |
| [`20261218_blendednet_overfit_28`](20261218_blendednet_overfit_28/) | BlendedNet `train` 前 3 构型 `28` 例（$\alpha \in [-9.91^\circ, +19.92^\circ]$, $M \in [0.09, 0.48]$），DPanel `free_filament` 精确基线（`1484` 面干净尖后缘 + 对称端盖） | `v1_additive_{armA,armB,pure}`（4ch 线性加性）<br>`v2_kirchhoff_{armA_aphynity,armB_aphynity,armB_pure,armB_hetero}`（5ch 乘加 + `asinh`）<br>**`v2_kirchhoff_armB_crease_h1`（折痕解耦 $H^1$）** | 基线：`CL=0.0413, CD=144.6 cts, Cp=0.3604`<br>v1 APHYNITY Arm B：`0.0103 / 20.1 cts / 0.2870`<br>v2 APHYNITY Arm B：`0.00487 / 4.35 cts / 0.2394`<br>**v2 Crease-$H^1$ Arm B：`0.00439 (best 0.00289) / 7.42 cts / 0.1523 (best 0.1481)`**<br>**v2 Pure Arm B：`0.00235 / 2.90 cts / 0.0689`**<br>v2 Hetero Arm B：`0.00449 / 6.70 cts / 0.2324` | ① v2 Kirchhoff 乘加头全指标较 v1 提升 **~2.5×**；<br>② 实测证实翼尖高吸力非 `90°` 平切角伪影，而是尖后缘翼尖涡跨越 `2.1 mm` 极薄端面的无黏物理奇点（圆头端盖反恶化至 `-111..-755`）；<br>③ **`surface_h1_norm` 接入几何折痕法向权重 $(\mathbf{n}_i\cdot\mathbf{n}_j)_+^2$ 后，全集 `Cp_RMSE` 骤降 `36%`（`0.2394 → 0.1523`），`case_0007` 端盖误差占比由 `76.4% → 7.5%`，附着/失速残差比升至 `1:47.6`**。 |

---

## 实验详情

### `20261218_blendednet_overfit_28`（v1 vs v2 Kirchhoff 架构演进与过拟合诊断）

- **实验目的**：在全量 9,700 例训练前，用小规模真实 BlendedNet 子集（`geom_000` 8 例、`geom_001` 10 例、`geom_002` 10 例）同时验证容量上限、Arm A vs Arm B 结构增益、APHYNITY 最小影响约束与残缺虚拟传感器收敛。
- **调参演进记录**：
  1. **v1 阶段（`200 epoch`, `lr=3e-3`, `batch=14`, `dual_every=10`）**：4 通道纯加性输出头 $\Delta C_p = \beta_\theta$ + 线性 $C_p$ 特征/线性 $H^1$ 范数。虽然载荷过拟合到 `CL=0.0103, CD=20.1 cts`，但 `α=16°–20°` 尖前缘/翼尖角无黏吸力峰（`Cp_panel = -50..-98`）导致表面 `Cp_RMSE` 卡在 `0.1795`（无正则）与 `0.2870`（APHYNITY）。
  2. **v2 阶段（`250 epoch`, 同超参）**：升级为 5 通道零初始化 Kirchhoff 乘加头 $\Delta C_p = \tanh(\alpha_\theta) C_p^{\text{panel}} + \beta_\theta$ + `asinh` 特征与表面 `asinh` $H^1$ 范数（commit `c56227f`）：
     - 无 $H^1$ 容量测试（`v2_kirchhoff_armB_pure`）：`Cp_RMSE` 骤降至 **`0.0689`**，`CL=0.00235, CD=2.90 cts, CMy=0.00091, Cf=0.00057`；
     - 正统 APHYNITY（`v2_kirchhoff_armB_aphynity`）：全集 `CL=0.00487, CD=4.35 cts, CMy=0.00124`；大迎角区（$\alpha \ge 10^\circ$, 10 例）`CL` 误差由基线 `0.1030 → 0.0102 (-90.1%)`，`CD` 由 `295.2 → 6.55 cts (-97.8%)`；附着区（$|\alpha|<6^\circ$）与失速区（$|\alpha|\ge 12^\circ$）表面修正比 $\|\Delta C_p\|_{\mathrm{rms}} = 0.039 / 0.639$；
     - 异构传感器验证（`v2_kirchhoff_armB_hetero`）：各 1/3 构型分别给全表面、32 稀疏测压点、仅 $(C_L, C_D)$（无力矩/无表面），收敛至 `CL=0.00449, CD=6.70 cts, Cp=0.2324`。
- **翼尖奇点专项排查与闭环修复（2026-12-18）**：
  1. **排除“平切 90° 锐边”假说**：在 `geom_000`（`case_0000` 低迎角与 `case_0007` $\alpha=19.9^\circ$）上对照 6 种端盖方案——平切端盖（`min_cp = -74.36`，低迎角 `-1.16` 在主翼内部）、结构化半圆端盖 `r=2 / r=3`（`-111.38 / -190.18`）、OpenVSP 原生 `CapUMaxOption=2` 圆头与 `3` 锐边（`-755.14 / -1862.28`，甚至低迎角 `CL=0.025` 也爆至 `-34.02`）。顶点势场拆解证实：真实根因是**翼尖涡环量势跃 $\Delta\mu \approx 0.0163$ 跨越距尖后缘仅 1 格处的 `Δz = 2.13 mm` 极薄翼型截面**（$|\nabla_s \mu| \sim \Delta\mu/\Delta z \approx 7.7 \implies C_p \approx -74$），细化圆头端盖反而更贴近 $1/t(x)$ 无黏奇点导致峰值放大；
  2. **网格端缓解（零增面）**：外翼段原均匀展向分布（`OutCluster=1.0, Δy=5.9 cm`）导致末站环量非单调跳变（`0.091 → 0.100 → 0`）；改为 `OutCluster=0.25` 后环量平滑椭圆衰减（`0.093 → 0.072 → 0.060 → 0`），`Cp < -20` 面数减半（`8 → 4`）、峰值降至 `-52.09`（`0.15` 时 `-43.99`），且高/低迎角相对 FUN3D 的 `Cp_RMSE` 同步改善（已设为 `export_blendednet_vsp_meshes` 默认值）；
  3. **APHYNITY $H^1$ 折痕解耦根治**：此前 `surface_h1_norm` 对所有共边邻面无差别施加 Dirichlet 光滑，跨 `90°` 翼尖棱边与 `180°` 尖后缘的伪梯度惩罚（`1/d^2 ~ 10^4`）锁死了端盖残差修正。接入分片光滑法向权重 $(\mathbf{n}_i\cdot\mathbf{n}_j)_+^2$（`v2_kirchhoff_armB_crease_h1`，commit `2102d49`）后：全集 `Cp_RMSE` 由 **`0.2394 → 0.1523`（最佳 `0.1481`，降 `38%`）**，`CL_mae = 0.00439`（最佳 `0.00289`），`CMy_mae = 0.00111`，`case_0007` 总 `Cp_RMSE` 由 **`0.730 → 0.3385`（-53.6%）**、端盖 MSE 占比由 **`76.4% → 7.5%`**，且附着/失速最小作用比提升至 **`1:47.6`**。
- **产物与图表**：
  - 训练曲线：[training_curves.png](20261218_blendednet_overfit_28/training_curves.png)（由 `python -m tools.neural.plot_training --exp-dir models/rans_head/20261218_blendednet_overfit_28` 生成）
  - 分析图表：[fig1 极曲线](20261218_blendednet_overfit_28/figures/fig1_test_a_polars.png)、[fig2 收敛与剖面](20261218_blendednet_overfit_28/figures/fig2_test_a_v1_vs_v2_convergence.png)、[fig3 表面 Cp/Cf 云图](20261218_blendednet_overfit_28/figures/fig3_test_a_surface_maps.png)、[fig4 误差分解与奇点占比](20261218_blendednet_overfit_28/figures/fig4_test_a_error_breakdown.png)


### 2026-12-19 全量 BlendedNet（874 train / 100 val / 99 个 test 几何的 L1 交集）
- 复现脚本：`tools/neural/run_full_blendednet.py`（`.58` GPU 0，缓存 `precomputed_v2` `1.2 GB`，指纹 `25371ffb3166c15b`，切分 hash `2778d631b89ca9bb`）
- 官方测试条件评估（806 个 L1 工况 / 99 几何，[报告](../../verification/neural/full_blendednet_blind_test.json)）：
  - `physics`: `CL=0.0317 | CD=152.9 cts (P95 520.3) | CMy=0.0135 | Cp=0.2655 | Cf=0.00152`
  - `route_a` (`DirectAeroNet`, 152k): `CL=0.0050 | CD=12.3 cts (P95 50.3) | CMy=0.0022 | Cp=0.0681 | Cf=0.00051 | ood=10.3%`
  - **`route_c_h1_020` (WINNER, 81k, `h1_weight=0.20`)**: **`CL=0.0040 | CD=10.4 cts (P95 44.7, p=9.7/f=3.9) | CMy=0.0017 | Cp=0.0799 | Cf=0.00062 | ood=4.8%`**（vs `route_a` 成对胜率 `CL 74.7% / CD 74.7% (-1.95 cts) / CMy 75.8%`；OOD 风险分离 `9.8 vs 22.5 cts` = **2.3×**）
  - `route_c_h1_100` (81k, `h1_weight=1.0`): `CL=0.0045 | CD=12.1 cts (P95 51.5) | CMy=0.0018 | Cp=0.1374 | Cf=0.00081 | ood=4.8%`
  - **`route_d1_swap` (快模式级联, `W=92` + 冻结 `h1_020`)**: **`CL=0.0046 | CD=10.7 cts (P95 44.2, p=10.0/f=3.9) | CMy=0.0020 | Cp=0.0795 | Cf=0.00064 | ood=5.1%`**（vs `route_a` 阻力胜率 **`71.7% (-1.61 cts)`**；OOD 风险分离 `9.9 vs 25.7 cts` = **2.6×**）
- 局部产物（gitignore）：`models/rans_head/20261219_full_blendednet/`（含 `stage3_route_comparison.png`、`stage3_regime_breakdown.png`、`stage3_tier2_gradients.png` 与 JSON 报告）。

### `20261220_unified_db_sanity`（Stage A：去锯齿重投影 + 原始 CFD 异常核查 + 统一五折库）
- **投影校准**：在代表性 `BlendedNet` 与 `Double-Delta` 上扫描 `(k_nearest, normal_weight)`，选定 **`k_nearest=8, normal_weight=0.08`**（`6d_area_weighted_v3`），光滑片 Dirichlet 粗糙度较 `k=1` 降至 **`0.476×`**，Laplacian 棋盘格变号率 `0.693 → 0.472`，后缘跨面渗漏 `0.024`，KKT 保载荷残差 `< 1e-7`。
- **分母台账（原始 `14,036` 条 = `11,887` 致密表面 + `2,149` 真实测压孔）**：
  - 剔除确认原始 CFD 缺陷 **`339` 例**：`BlendedNet` `250`（热力学/摩阻异常 `145`、双边对称破缺 `91`、表/VTK 载荷矛盾 `14`）+ `Double-Delta` `89`（`AUSM` 回退发散 `58`、对称破缺 `31`）；
  - 隔离真实跨声速激波 OOD **`755` 例**（`OptiWing3D 701`、`MF-VortexNet 36`、`BlendedNet 18`，单独写入 `transonic_guard_audit.json`）；
  - 单独追踪洁净 RANS 但 DPanel 自由尾迹 L1 未收敛样本 **`652` 例**（均来自 `BlendedNet`）；
  - **正式五折活跃池：`12,290` 例 / `2,165` 几何实体**（`blendednet 8,543`、`double_delta 2,335`、`optiwing3d 804`、`mf_vortexnet 608`；精确冻结尾迹 VJP 有效 `12,261` 例）；`TUD-PROWIM-CAMB`（`86` 例风洞极曲线）独立作外部零样本基准。
- **产物（gitignore）**：[`sanity_report.json`](20261220_unified_db_sanity/sanity_report.json)、[`fig1_projection_dealiasing.png`](20261220_unified_db_sanity/fig1_projection_dealiasing.png)、[`fig2_confirmed_raw_anomalies.png`](20261220_unified_db_sanity/fig2_confirmed_raw_anomalies.png)、[`fig3_unified_5fold_coverage.png`](20261220_unified_db_sanity/fig3_unified_5fold_coverage.png)。

### `20261220_features_v3_cv5`（Stage B：零侧滑正交 `features_v3` + 统一 1 折过拟合与 5 折交叉验证）
- **特征正交化核验（`516,096` 面元）**：引入 `dx_mid`（整机中弦纵向偏置）、`psi_sonic`（超临界压缩斜坡）、光滑 `tanh` `xi_stag_hat` 后，`passed_r_lt_085 = true`（`max|r| = 0.7540`，`dx_mid` vs `log_c_loc`）、`passed_vif_lt_8 = true`（`max_VIF = 6.735` on `xi_hat`，其余均 `< 4.7`）；Zhang & Drela Group-Lasso 审计显示 24 通道均衡有效。
- **1 折过拟合容量核验（`fold_0 = 2,452` 例，`60 ep`, `batch=32`, `h1=0.05`, `balance_temp=0.5`）**：`Route C v3` 全集收敛至 `CL=0.0052 / CD=13.7 cts (P95 55.8, p=13.3/f=3.3) / CMy=0.0040 / Cp=0.0589 / Cf=0.00039`（`blendednet CD 145.8→10.8`、`double_delta 829.8→26.0`、`mf_vortexnet 174.0→16.5`、`optiwing3d 25.2→7.0 cts`）。
- **5 折 OOF 分数据集汇总（`12,290` 有效配对样本；`batch=64`, `epochs=60`, `h1=0.20`, `balance_temp=0.5`）**：
  - `blendednet`（`n=8,543`, 基线 `CL=0.0302 / CD=148.7 cts`）：`route_c_v3` `CL=0.0038 / CD=10.91 (P95 45.6) / CMy=0.0016 / Cp=0.0671(med 0.0492) / Cf=0.00042`（vs `route_a_v3` `0.0052 / 12.69`、`route_c_v3_fast` `0.0048 / 11.49`）；
  - `double_delta`（`n=2,335`, 基线 `CL=0.1198 / CD=990.1 cts`）：`route_c_v3` `CL=0.0088 / CD=24.22 (P95 67.7) / CMy=0.0122 / Cp=0.1761(med 0.1144) / Cf=0.00022`（vs `v2` `Cp=0.4022(med 0.2940)`、`route_a_v3` `CD=40.27`、`route_c_v3_fast` `CD=29.11 / Cp=0.1218`）；
  - `mf_vortexnet`（`n=608`, 基线 `CL=0.0275 / CD=163.7 cts`）：`route_c_v3` `CL=0.0083 / CD=28.88 (P95 94.3) / CMy=0.0022 / taps=0.0762`（vs `route_a_v3` `CD=34.64 / taps=0.0866`）；
  - `optiwing3d`（`n=804`, 基线 `CL=0.0302 / CD=26.0 cts`）：`route_c_v3` `CL=0.0076 / CD=6.90 (P95 21.5) / taps=0.0676`（vs `route_a_v3` `CD=13.11 / taps=0.0795`）。
- **分工况汇总（`route_c_v3`）**：附着低马赫（`n=3,342`）`CL=0.0011 / CD=4.58 cts (P95 12.9) / Cp=0.0335`；高亚声速 `M>=0.35`（`n=3,989`）`CL=0.0062 / CD=13.57 cts (P95 51.9) / Cp=0.0702 / taps=0.0715`；大迎角 `|α|>=12°`（`n=4,308`）`CL=0.0096 / CD=28.43 cts (P95 83.4)`。
- **风险与离群诊断**：① 默认 5% 分位马氏 OOD 对 `CD > 25 cts` 尾部召回仍低（`route_c_v3` `8.57%`、接受组 MAE `13.76 cts`）；② `route_c_v3` `fold_4` `mean Cp=0.1461`（中位 `0.0653`）与 `route_c_v2` 全部 5 折 `0.130–0.148` 均源于尖锐前缘 `double_delta` `18°–19°` 无粘 `|max Cp_panel|=265..469`（RANS `3.5–6.0`）漏过 Kirchhoff `alpha_cp`；③ 快模式 `route_c_v3_fast` 全 5 折无尖峰（`Cp=0.0803±0.0022`）。Stage C 将引入物理真空极限平滑饱和与选择感知护栏。
