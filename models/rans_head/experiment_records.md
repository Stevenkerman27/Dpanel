# Panel → RANS 修正头（$F_a$）实验记录

更新：2026-12-18。本目录存放 `AphynityCorrectionNet` 的所有训练实验权重（`best.pt`）、指标（`metrics.json`）、日志（`train.log`）与可视化图表（`training_curves.png` / `figures/`）。

## 当前正式选型候选

- **暂定主干**：`Arm B (hybrid_k3)` + **v2 零初始化乘加输出头**（`width=64, edge_width=24, heads=4, layers=2, slices=[16, 8], include_normal_dot=True`，`81,397` 参数，FP32）
- **状态**：已完成阶段 1 全部 P0-A/B/C 修复（目标 $C_f$ 切向化、约束最小二乘保载荷投影、严格 L1 有效解过滤、折痕去耦 `grad_cp` 与多指标复合选模）及阶段 2 BWB 自由尾迹/投影闭合攻关（`53/56 = 94.6%` L1 有效率，投影 CD MAE `1.10 counts`）；待启动阶段 3（100+30 构型留出集 Route A/C/D 对照与仅修 $C_f$/$C_p$/联修消融）。

---

## 实验总览

[20261218_pilot_audit](../../verification/neural/README.md)：复核第 197 轮修正头与第 498 轮代理。真实出口修正改善未见构型阻力但升力、力矩退化；原 Phase 0 计时只测随机面心。下表均为历史同集拟合。

| 实验目录 | 数据与划分 | 对比变体（`best.pt`） | 关键指标（28 例同集过拟合） | 结论与主要发现 |
|---|---|---|---|---|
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
