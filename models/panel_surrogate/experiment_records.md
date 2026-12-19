# DPanel 面板代理（$\hat{F}_p$）实验记录

更新：2026-12-19。本目录存放 `PanelSurrogateNet`（纯 No-Token Transolver 及其梯度/切换一致性增强变体）的所有训练权重（`best.pt`）、指标（`metrics.json`）、日志与可视化图表。

## 当前状态与选型（阶段 3 已锁定 **Route D1-Swap**）

- **正式选型**：**`PanelSurrogateNet`（No-Token Transolver + $K=3$ 折痕感知局部边残差 + Sobolev VJP `--vjp-weight 0.5` + 冻结 $F_a$ 切换一致性 `--swap-weight 1.0`）**（`width=92, edge_width=24, heads=4, layers=2, slices=[16, 8]`，`152,180` 参数，硬壁面切向投影 $\mathbf{u}_e \cdot \mathbf{n} = 0$）。
- **阶段 3 跨构型决策结论（30 个未见 BWB 构型，252 例）**：
  - 冻结 $F_a$ 切换一致性约束将 Exact→Fast 切换阻力偏差从 `10.68 cts (P95 51.78)` 腰斩至 **`4.97–5.06 cts (P95 18.87–21.89)`**（双种子一致）；
  - 端到端高速精度达 **`CL=0.0074 / CD=15.3 cts (P95 57.3) / CMy=0.0030`**（阻力追平真实自由尾迹 Route C `15.3 cts`，显著优于单网蒸馏 D2 `18.3–19.1 cts` 与直预测 Route A `20.0 cts`）；
  - 未见构型精确面板 VJP 余弦达 **`0.964 / 0.950 / 0.967`**，且 18 组真实 OpenVSP 设计模式耦合导数对齐 **`dCL/dCD/dCMy cos = 0.854 / 0.903 / 0.997`**、重剖分网格不变性 `1.75 cts`（优 Route A/D2 `12×–14×`）。
- **20261219_coverage_review**：用全量冻结权重重放 100 个验证几何的 885 个载荷工况，D1 CD MAE 10.86、P95 42.24 counts，OOD 漏报 80/95 个单例误差 >25 counts 的工况。跨模型记录统一见[复审](../../verification/neural/README.md)，原始指标位于 rans_head 同名实验。

---

## 实验总览

[20261218_pilot_audit](../../verification/neural/README.md)：K=3 + VJP 第 498 轮与修正头串联，双方见过的 16 例切换 CD MAE 18.96 counts；16/16 为梯度可得，7/16 通过自由尾迹 L1。跨模式指标统一存于修正头实验目录。

| 实验目录 | 数据与标签 | 对比变体（`best.pt`） | 关键指标 | 结论与下一步行动 |
|---|---|---|---|---|
| [`20261219_stage3_130g`](20261219_stage3_130g/) | BlendedNet 锁定 `99 train (813, vjp=810) / 30 val (252)` 跨构型留出集（严格 L1 自由尾迹，`100 ep, batch=32, lr=2e-3`） | `route_d1_base_s42`（`vjp=0.5, swap=0`）<br>**`route_d1_swap_s42/s43`（`vjp=0.5, swap=1.0`，冻结 Route C `hybrid_k3`）** | `d1_base`：`cp_main=0.0871, CL=0.0099, CDp=7.2 cts`，`vjp_cos=0.969/0.959/0.970 (relL2=0.245)`；切换偏差 `CL=0.0063 / CD=10.68 cts (P95 51.8)`，端到端 `CD=19.4 cts (P95 74.1)`<br>**`d1_swap_s42`**：切换偏差 **`CL=0.0045 / CD=5.06 cts (P95 21.9) / CMy=0.0017`**，端到端 **`CL=0.0074 / CD=15.3 cts (P95 57.3) / CMy=0.0030`**；<br>**`d1_swap_s43`**：切换偏差 **`CL=0.0049 / CD=4.97 cts (P95 18.9) / CMy=0.0017`**，端到端 **`CD=16.1 cts (P95 58.6)`** | ① 冻结 $F_a$ 切换一致性损失根治了级联误差放大（切换 CD 降 53%、端到端追平 Exact Mode `15.3 cts`）；<br>② Tier 2 真实 OpenVSP 设计模式耦合导数 `dCD/dp cos` 从 `0.569 → 0.903`（`relL2 1.03 → 0.43`）；<br>③ 锁定为快模式正式方案，全量阶段微调宽度压入 `≤2.0×` 速度门禁。 |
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


### 2026-12-19 全量 BlendedNet Route D1-Swap（`W=92, use_k3, vjp=0.5, swap=1.0`）闭环
- 配置：冻结 `route_c_h1_020_s42`（81k），全量 `7,174` 训练算例（`7,149` 有效 VJP）/ `808` 验证算例，45 epochs，`batch=32`，`~35.5 s/ep`（`.58` GPU 0）。
- 验证集面元 VJP 对齐（best.pt 第 44 轮）：`cp=0.0873 (main=0.0486) | u=0.0290 | CL=0.0048 | CDp=3.89 cts | CMy=0.0023 | vjp_cos=0.985/0.982/0.986 (relL2=0.159)`。
- Exact→Fast 切换偏差（val）：`CL=0.0021 | CD=2.58 cts (P95 9.21) | CMy=0.00093 | Cp=0.0328 | Cf=0.00010`。
- 官方测试的 L1 交集（806 例 / 99 几何）：`CL=0.0046 | CD=10.7 cts (P95 44.2) | CMy=0.0020 | Cp=0.0795 | Cf=0.00064`（与 C 的工况加权 CD MAE 差 +0.315 counts）。
- Tier 2 真实 OpenVSP 设计微扰梯度（17 模态）：`dCL/dp cos=0.9589 (rel 0.310) | dCD/dp cos=0.9858 (rel 0.168, 100% 同号) | dCMy/dp cos=0.9933 (rel 0.118, 100% 同号)`。
- 网格不变性（`W=25→33`）：`2.14 cts`（vs `route_a` `6.33 cts`，**3.0×** 更稳）。
- 局部指标：`models/panel_surrogate/20261219_full_blendednet/route_d1_swap_s42_metrics.json`。
