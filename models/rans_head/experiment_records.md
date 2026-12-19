# Panel → RANS 修正头（$F_a$）实验记录

更新：2026-12-19。本目录存放 `AphynityCorrectionNet` 与对照基线 `DirectAeroNet` 的所有训练实验权重（`best.pt`）、指标（`metrics.json`）、日志（`train.log`）与可视化图表（`*.png`）。

## 当前正式选型（阶段 3 跨构型决策已锁定）

- **正式修正头主干（Route C）**：`Arm B (hybrid_k3)` + **v2 零初始化 Kirchhoff 乘加头** + 折痕感知 `include_normal_dot=True`（`width=64, edge_width=24, heads=4, layers=2, slices=[16, 8]`，`81,397` 参数，FP32）。
- **阶段 3 结论（[stage3_bwb_audit.json](../../verification/neural/stage3_bwb_audit.json)，锁定 99 train / 30 val 跨构型盲测，252 例）**：Route C 双种子验证 `CL=0.0057–0.0060 / CD=15.2–15.7 cts (P95 57.1–59.7) / CMy=0.0023–0.0025`，全面击败 2× 参数量的无 Panel 基线 Route A（`0.0083–0.0084 / 19.3–20.1 cts / 0.0035–0.0036`）及单网蒸馏 Route D2（`0.0082 / 18.3–19.1 cts`）；快模式 **Route D1-Swap** 阻力追平 Route C（`15.3 cts / P95 57.3`）并在网格不变性（`1.75 vs 20.8–24.2 cts`）、OOD 风险分离（`2.8×`）与真实 OpenVSP 设计模式梯度（`dCD/dp cos=0.903`）上全面胜出。全量 BlendedNet 自由尾迹增量预计算已于 `.58` GPU 0 启动；全量训练调优建议将 `h1_weight` 由 `1.0` 调轻至 `0.15–0.25` 以兼顾表面场精度（`noh1` 实测 `Cp=0.0688, Cf=0.00066`）与阻力泛化。

---

## 实验总览

[20261218_pilot_audit](../../verification/neural/README.md)：复核第 197 轮修正头与第 498 轮代理。真实出口修正改善未见构型阻力但升力、力矩退化；原 Phase 0 计时只测随机面心。下表均为历史同集拟合。

| 实验目录 | 数据与划分 | 对比变体（`best.pt`） | 关键指标 | 结论与主要发现 |
|---|---|---|---|---|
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


### 2026-12-19 全量 BlendedNet（874 train / 100 val / 99 官方盲测 test）闭环
- 复现脚本：`tools/neural/run_full_blendednet.py`（`.58` GPU 0，缓存 `precomputed_v2` `1.2 GB`，指纹 `25371ffb3166c15b`，切分 hash `2778d631b89ca9bb`）
- 官方盲测（`806` L1 算例 / `99` 未见几何，[full_blendednet_blind_test.json](../../verification/neural/full_blendednet_blind_test.json)）：
  - `physics`: `CL=0.0317 | CD=152.9 cts (P95 520.3) | CMy=0.0135 | Cp=0.2655 | Cf=0.00152`
  - `route_a` (`DirectAeroNet`, 152k): `CL=0.0050 | CD=12.3 cts (P95 50.3) | CMy=0.0022 | Cp=0.0681 | Cf=0.00051 | ood=10.3%`
  - **`route_c_h1_020` (WINNER, 81k, `h1_weight=0.20`)**: **`CL=0.0040 | CD=10.4 cts (P95 44.7, p=9.7/f=3.9) | CMy=0.0017 | Cp=0.0799 | Cf=0.00062 | ood=4.8%`**（vs `route_a` 成对胜率 `CL 74.7% / CD 74.7% (-1.95 cts) / CMy 75.8%`；OOD 风险分离 `9.8 vs 22.5 cts` = **2.3×**）
  - `route_c_h1_100` (81k, `h1_weight=1.0`): `CL=0.0045 | CD=12.1 cts (P95 51.5) | CMy=0.0018 | Cp=0.1374 | Cf=0.00081 | ood=4.8%`
  - **`route_d1_swap` (快模式级联, `W=92` + 冻结 `h1_020`)**: **`CL=0.0046 | CD=10.7 cts (P95 44.2, p=10.0/f=3.9) | CMy=0.0020 | Cp=0.0795 | Cf=0.00064 | ood=5.1%`**（vs `route_a` 阻力胜率 **`71.7% (-1.61 cts)`**；OOD 风险分离 `9.9 vs 25.7 cts` = **2.6×**）
- 局部产物（gitignore）：`models/rans_head/20261219_full_blendednet/`（含 `stage3_route_comparison.png`、`stage3_regime_breakdown.png`、`stage3_tier2_gradients.png` 与 JSON 报告）。
