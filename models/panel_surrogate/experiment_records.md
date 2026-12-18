# DPanel 面板代理（$\hat{F}_p$）实验记录

更新：2026-12-18。本目录存放 `PanelSurrogateNet`（纯 No-Token Transolver 及其梯度增强变体）的所有训练权重（`best.pt`）、指标（`metrics.json`）、日志与可视化图表（`training_curves.png`）。

## 当前状态与选型

- **基础构型**：纯 No-Token Transolver（`width=92, heads=4, layers=2, slices=[16, 8], ffn_ratio=2`，`142,452` 参数，FP32），硬壁面切向投影 $\mathbf{u}_e \cdot \mathbf{n} = 0$。
- **阶段结论**：已完成 Phase 0 速度基准（RTX PRO 6000 单模型 `10.75 ms/batch`，与 Arm B 串联前向+全几何 VJP 仅 `0.413 ms/架`）及 **16 例 BlendedNet 有无精确 DPanel VJP 监督的过拟合对比**；尚未构建多构型免费 DPanel 预训练集与全量训练。

---

## 实验总览

| 实验目录 | 数据与标签 | 对比变体（`best.pt`） | 关键指标（16 例同集过拟合，250 步） | 结论与下一步行动 |
|---|---|---|---|---|
| [`20261218_blendednet_vjp_overfit_16`](20261218_blendednet_vjp_overfit_16/) | BlendedNet `train` 前 16 例，7 例附带精确 DPanel 冻结尾迹隐式伴随 $\partial(C_L, C_{D,p}, C_{M,y})/\partial\mathbf{X}$（单例 `0.48 s`）；9 例因冷启动隐式伴随 `relative_step` 略超 `1e-8` 门限跳过 | `no_vjp`（`--vjp-weight 0.0`）<br>`with_vjp_0p5`（`--vjp-weight 0.5`） | `no_vjp`：`Cp=0.3553, u_e=0.1130, CL=0.0193, CDp=11.1 cts`，**顶点梯度余弦 `-0.073 / -0.143 / -0.110`（`relL2=2.406`）**<br>`with_vjp_0p5`：`Cp=0.3986, u_e=0.1356, CL=0.0448, CDp=23.9 cts`，**顶点梯度余弦 `+0.713 / +0.446 / +0.724`（`relL2=0.753`）** | ① **仅监督场/载荷时代理梯度方向完全错误**，必须开启 DPanel VJP 监督；<br>② 当前代理无 $K=3$ 局部边残差且 `250` 步未收透（梯度余弦仍在单调上升），待补 $K=3$ 边残差并增加步数打穿过拟合；<br>③ 需排查前向 `gamma` 热启动隐式伴随，提高 VJP 标签覆盖率。 |

---

## 实验详情

### `20261218_blendednet_vjp_overfit_16`（精确 DPanel VJP 二阶梯度监督验证）

- **实验目的**：验证两件核心假设——① 不加梯度监督只拟合表面 $C_p/\mathbf{u}_e$ 时，$\hat{F}_p$ 的顶点敏感性 $\partial/\partial\mathbf{X}$ 是否可靠；② 加入 `compute_exact_panel_load_gradients` 的二阶 `autograd` Sobolev VJP 监督后，顶点梯度一致性提升幅度。
- **训练配置**：`width=92, heads=4, layers=2, slices=[16, 8]`、`epochs=250, batch=16, lr=3e-3`（每 epoch 仅 1 次参数更新，共 250 步）；损失含 `asinh(Cp)` MSE、`u_e` MSE、`0.15 * grad_cp`、`0.25 * loads`、`2e-3 * slice_balance` 与 `--vjp-weight`。
- **关键观测**：
  - `no_vjp` 到第 250 步时表面场与载荷收敛较好（`CL=0.0193`, `CDp=11.1 cts`），但顶点梯度与真 DPanel 呈负相关（`-0.073 / -0.143 / -0.110`），直接送入优化器会导致形状寻优方向反向；
  - `with_vjp_0p5` 仅用 `250` 次更新便将顶点梯度余弦推升至 **`+0.713 / +0.446 / +0.724`**、`relL2` 降至 `0.753`（降 `3.2×`）且曲线仍在上升（见右图）；
  - 下步调优方向：为 `PanelSurrogateNet` 引入低开销 $K=3$ 局部边卷积（改善顶点局地差分表示）、提高梯度更新步数（`1000` 步验证过拟合极值 `vjp_cos > 0.95`），并在预计算时传入前向 `gamma` 降低 `status=2/5` 跳过率。
- **产物与图表**：
  - 训练曲线：[training_curves.png](20261218_blendednet_vjp_overfit_16/training_curves.png)（由 `python -m tools.neural.plot_training --exp-dir models/panel_surrogate/20261218_blendednet_vjp_overfit_16` 生成）
