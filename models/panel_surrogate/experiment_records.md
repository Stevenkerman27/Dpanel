# DPanel 面板代理（$\hat{F}_p$）实验记录

更新：2026-12-18。本目录存放 `PanelSurrogateNet`（纯 No-Token Transolver 及其梯度增强变体）的所有训练权重（`best.pt`）、指标（`metrics.json`）、日志与可视化图表（`training_curves.png`）。

## 当前状态与选型

- **推荐主干**：**No-Token Transolver + $K=3$ 折痕感知局部边残差**（`use_local_k3=True, include_normal_dot=True, width=92, edge_width=24, heads=4, layers=2, slices=[16, 8], ffn_ratio=2`，`152,180` 参数，硬壁面切向投影 $\mathbf{u}_e \cdot \mathbf{n} = 0$）。
- **阶段结论**：已完成阶段 1 真实顶点 VJP 同口径基准（PRO 6000 `B=64` 真实 BWB `1,484` 面：`single_net_k3_distill` **`0.277 ms/架` / `1.15×`**, 级联 `fast_mode_arm_a/b` `0.505/0.562 ms/架` / `2.10×/2.34×`，见 [vertex_vjp_pro6000.json](../../verification/neural/vertex_vjp_pro6000.json)）及阶段 2 严格有效解 VJP 覆核（`53/53 = 100%` of valid L1，占总 56 例 `94.6%`）；下一步在阶段 3 100+30 构型留出集上正面对比 D1（物理一致级联）与 D2（单网蒸馏）。

---

## 实验总览

[20261218_pilot_audit](../../verification/neural/README.md)：K=3 + VJP 第 498 轮与修正头串联，双方见过的 16 例切换 CD MAE 18.96 counts；16/16 为梯度可得，7/16 通过自由尾迹 L1。跨模式指标统一存于修正头实验目录。

| 实验目录 | 数据与标签 | 对比变体（`best.pt`） | 关键指标（16 例同集过拟合） | 结论与下一步行动 |
|---|---|---|---|---|
| [`20261218_blendednet_vjp_overfit_16`](20261218_blendednet_vjp_overfit_16/) | BlendedNet `train` 前 16 例，7/16 例附带精确 DPanel 伴随 VJP（`0.48 s/例`）；250 步（`batch=16`） | `no_vjp`（`vjp=0.0`）<br>`with_vjp_0p5`（`vjp=0.5`） | `no_vjp`：`Cp=0.3553, CL=0.0193`，**梯度余弦 `-0.073 / -0.143 / -0.110` (`relL2=2.406`)**<br>`with_vjp_0p5`：`Cp=0.3986, CL=0.0448`，**梯度余弦 `+0.713 / +0.446 / +0.724` (`relL2=0.753`)** | 证伪无 VJP 场拟合路线（梯度反向）；暴露 250 步未收透、缺局部边算子与冷启动 VJP 跳过率高三大瓶颈。 |
| [`20261218_blendednet_vjp_overfit_16_k3`](20261218_blendednet_vjp_overfit_16_k3/) | 同 16 例，接入 `_FixedWakeImplicit` 精确全牛顿抛光后 **16/16（100%）** 均通过 `relative_step <= 1e-8` 门限；1,000 步（`500 ep, batch=8, lr=3e-3`） | `no_k3_no_vjp`（142k）<br>`no_k3_vjp0p5`（142k）<br>**`k3_vjp0p5`（152k, `+K=3`）** | `no_k3_no_vjp`：`Cp=0.2170 (main 0.1460), CL=0.0103, CDp=6.7 cts`，梯度余弦 `+0.096/+0.068/+0.090` (`relL2=1.752`)<br>`no_k3_vjp0p5`：`Cp=0.2796 (main 0.2146), CL=0.0242, CDp=12.1 cts`，梯度余弦 `+0.768/+0.765/+0.778` (`relL2=0.607`)<br>**`k3_vjp0p5`：`Cp=0.2274 (main 0.1564), u_e=0.0727, CL=0.0180, CDp=5.5 cts`，梯度余弦 `+0.925 / +0.922 / +0.931` (`relL2=0.369`)** | ① **仅增 `6.8%` 参数的 $K=3$ 局部边残差将 VJP 梯度余弦从 `0.77 → 0.925–0.931`、`relL2` 降 `40%`、`CDp` 误差减半至 `5.5 cts`**；<br>② 即使 1,000 步，`no_vjp` 梯度仍近正交（`0.07–0.10`）；<br>③ 附着工况 `Cp_rmse = 0.065–0.096`，残余误差集中于高迎角 `-50..-74` 翼尖吸力尖峰。 |

---

## 实验详情

### `20261218_blendednet_vjp_overfit_16_k3`（100% 精确 VJP 覆盖 + $K=3$ 几何边残差 1,000 步过拟合）

- **前置修复（VJP 覆盖率 `44% → 100%`）**：根因定位为 `TorchStructuredPressureKutta` 的 Gauss-Newton 步在三维非零曲率后缘处以 `ftol=1e-11` 线性早停，导致 `relative_step = 1.1e-8..4.7e-7` 略超 `1e-8` 门限。在 `panel/p1_cst_gradient.py::_FixedWakeImplicit.forward` 复用既有 Cholesky 完整 Hessian 增加最多 8 步带回溯的**精确全牛顿抛光**（不放松任何门限，`relative_step <= 1e-8` 时零开销直通），BlendedNet 前 16 例（含 $\alpha = 19.9^\circ, 16.2^\circ, -9.8^\circ$）VJP 成功率由 **`7/16 (43.8%)` 跃升至 `16/16 (100.0%)`**。
- **架构对比（`500 ep, batch=8, lr=3e-3`，1,000 次更新）**：
  - `no_k3_no_vjp` 即使 1,000 步场与载荷收敛（`CL=0.0103, CDp=6.7 cts`），顶点梯度仍近正交（`cos = 0.096 / 0.068 / 0.090, relL2 = 1.752`）；
  - `no_k3_vjp0p5` 纯全局切片受限于缺乏 1 跳局地偶极差分，1,000 步收在 `cos = 0.768 / 0.765 / 0.778 (relL2 = 0.607)` 且拖累场精度（`Cp_main = 0.2146, CDp = 12.1 cts`）；
  - **`k3_vjp0p5`（`PanelSurrogateNet(use_local_k3=True, edge_width=24)`）** 同步刷新全部梯度与载荷指标：**`vjp_cos(CL/CDp/CMy) = 0.925 / 0.922 / 0.931`**、**`relL2 = 0.369`**、**`CDp = 5.5 cts`**、**`u_e = 0.0727`**、**`Cp_main = 0.1564`**（附着区 `0.065–0.096`）。
- **产物与图表**：
  - 训练曲线：[training_curves.png](20261218_blendednet_vjp_overfit_16_k3/training_curves.png)（由 `python -m tools.neural.plot_training --exp-dir models/panel_surrogate/20261218_blendednet_vjp_overfit_16_k3` 生成）

### `20261218_blendednet_vjp_overfit_16`（首轮 250 步精确 DPanel VJP 监督验证）

- **实验目的**：验证两件核心假设——① 不加梯度监督只拟合表面 $C_p/\mathbf{u}_e$ 时，$\hat{F}_p$ 的顶点敏感性 $\partial/\partial\mathbf{X}$ 是否可靠；② 加入 `compute_exact_panel_load_gradients` 的二阶 `autograd` Sobolev VJP 监督后，顶点梯度一致性提升幅度。
- **训练配置**：`width=92, heads=4, layers=2, slices=[16, 8]`、`epochs=250, batch=16, lr=3e-3`（每 epoch 仅 1 次参数更新，共 250 步）；损失含 `asinh(Cp)` MSE、`u_e` MSE、`0.15 * grad_cp`、`0.25 * loads`、`2e-3 * slice_balance` 与 `--vjp-weight`。
- **关键观测**：
  - `no_vjp` 到第 250 步时表面场与载荷收敛较好（`CL=0.0193`, `CDp=11.1 cts`），但顶点梯度与真 DPanel 呈负相关（`-0.073 / -0.143 / -0.110`），直接送入优化器会导致形状寻优方向反向；
  - `with_vjp_0p5` 仅用 `250` 次更新便将顶点梯度余弦推升至 **`+0.713 / +0.446 / +0.724`**、`relL2` 降至 `0.753`（降 `3.2×`）且曲线仍在上升（见右图）；
  - 下步调优方向：为 `PanelSurrogateNet` 引入低开销 $K=3$ 局部边卷积（改善顶点局地差分表示）、提高梯度更新步数（`1000` 步验证过拟合极值 `vjp_cos > 0.95`），并在预计算时传入前向 `gamma` 降低 `status=2/5` 跳过率。
- **产物与图表**：
  - 训练曲线：[training_curves.png](20261218_blendednet_vjp_overfit_16/training_curves.png)（由 `python -m tools.neural.plot_training --exp-dir models/panel_surrogate/20261218_blendednet_vjp_overfit_16` 生成）
