# Panel → RANS 修正头（$F_a$）实验记录

更新：2026-12-18。本目录存放 `AphynityCorrectionNet` 的所有训练实验权重（`best.pt`）、指标（`metrics.json`）、日志（`train.log`）与可视化图表（`training_curves.png` / `figures/`）。

## 当前正式选型候选

- **暂定主干**：`Arm B (hybrid_k3)` + **v2 零初始化 Kirchhoff 乘加输出头**（`width=64, edge_width=24, heads=4, layers=2, slices=[16, 8]`，`81,236` 参数，FP32）
- **状态**：已完成 Phase 0 速度门禁（RTX PRO 6000 串联快代理全流程 `0.413 ms/架`，`1.49×` GRASS-plane `A-no-token`）及 **28 例 BlendedNet 真实数据集过拟合诊断**；尚未启动全量泛化训练。

---

## 实验总览

| 实验目录 | 数据与划分 | 对比变体（`best.pt`） | 关键指标（28 例同集过拟合） | 结论与主要发现 |
|---|---|---|---|---|
| [`20261218_blendednet_overfit_28`](20261218_blendednet_overfit_28/) | BlendedNet `train` 前 3 构型 `28` 例（$\alpha \in [-9.91^\circ, +19.92^\circ]$, $M \in [0.09, 0.48]$），DPanel `free_filament` 精确基线（`1484` 面干净尖后缘 + 对称端盖） | `v1_additive_{armA,armB,pure}`（4ch 线性加性）<br>`v2_kirchhoff_{armA_aphynity,armB_aphynity,armB_pure,armB_hetero}`（5ch 乘加 + `asinh`） | 基线：`CL=0.0413, CD=144.6 cts, Cp=0.3604`<br>v1 APHYNITY Arm B：`0.0103 / 20.1 cts / 0.2870`<br>**v2 APHYNITY Arm B：`0.00487 / 4.35 cts / 0.2394`**<br>**v2 Pure Arm B：`0.00235 / 2.90 cts / 0.0689`**<br>v2 Hetero Arm B：`0.00449 / 6.70 cts / 0.2324` | ① v2 Kirchhoff 乘加头全指标较 v1 提升 **~2.5×**，验证容量充足；<br>② Arm B 在载荷/力矩全面优于 Arm A；<br>③ APHYNITY 附着区残差仅为失速区 `1/16`；<br>④ 暴露平切翼尖端盖 `90°` 锐边奇点（`0.13%` 面积，占 `v2_aphynity` `α=19.9°` `Cp` MSE 的 `76.4%`）。 |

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
- **关键问题定位（后续改造线索）**：对 `case_0007 (α=19.92°)` 按面元拆解显示，主翼壁面 `Cp_RMSE` 已从 `1.28 → 0.355 (APHYNITY) / 0.097 (Pure)`；残余 `0.730` 总误差中 **`76.4%` 来自仅占整机面积 `0.127%` 的 `24` 个平切翼尖端盖面**（`Cp_panel = -74.36` 的 90° 锐边绕流奇点受 $H^1$ 惩罚抑制未压平）。
- **产物与图表**：
  - 训练曲线：[training_curves.png](20261218_blendednet_overfit_28/training_curves.png)（由 `python -m tools.neural.plot_training --exp-dir models/rans_head/20261218_blendednet_overfit_28` 生成）
  - 分析图表：[fig1 极曲线](20261218_blendednet_overfit_28/figures/fig1_test_a_polars.png)、[fig2 收敛与剖面](20261218_blendednet_overfit_28/figures/fig2_test_a_v1_vs_v2_convergence.png)、[fig3 表面 Cp/Cf 云图](20261218_blendednet_overfit_28/figures/fig3_test_a_surface_maps.png)、[fig4 误差分解与奇点占比](20261218_blendednet_overfit_28/figures/fig4_test_a_error_breakdown.png)
