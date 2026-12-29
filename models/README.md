# Neural Model Registry & Artifact Directory (`models/`)

按项目产物管理规范（[AGENTS.md](../AGENTS.md)），所有神经网络模型训练权重（`.pt`）、结构化指标（`metrics.json`）、运行日志（`.log`）与训练/流场可视化图（`.png`）必须按模型分支存放在本目录下，**严禁将产物写到工作区外**。二进制权重、日志与图片均由 `.gitignore` 忽略，Git 仅追踪各子目录的架构与实验记录文档。

> 独立于白盒 Track 1 / Track 2；训练与制标基线锁死 **Track 1 固定尾迹**，唯一现役特征契约 `v5`（见 [docs/README.md](../docs/README.md)）。

## 目录结构

| 目录 | 对应模块与物理职责 | 实验记录 |
|---|---|---|
| [`panel_surrogate/`](panel_surrogate/) | **DPanel 面板基线代理 $\hat{F}_p$**（`PanelSurrogateNet`：复用 `SurfaceOperatorTrunk` 的单 GEMM No-Token Transolver + 可选 $K=3$ 边残差，拟合 Track 1 固定尾迹 **5 通道物理出口** $(C_p^{\text{panel}}, \mathbf{u}_e, \tilde{\phi})$、`gamma_te` 及顶点梯度 $\partial/\partial\mathbf{X}$） | [panel_surrogate/experiment_records.md](panel_surrogate/experiment_records.md) |
| [`rans_head/`](rans_head/) | **Panel → RANS 修正预测头 $F_a$**（`AphynityCorrectionNet`：复用 `SurfaceOperatorTrunk`，Arm A `no_token` / Arm B `hybrid_k3` + Kirchhoff 饱和乘加头 + `FEATURE_SCHEMA_V5` `(16, 13, 3)` + APHYNITY $H^1$ 最小范数 + 虚拟传感器） | [rans_head/experiment_records.md](rans_head/experiment_records.md) |

## 单次实验目录约定

每次训练在对应分支下独立建实验文件夹（如 `20261218_blendednet_overfit_28/`）：
- 权重与结构化数据：`best.pt`、`metrics.json`、`train.log`（或按变体建子目录如 `arm_b_aphynity/`）；
- 可视化图：由独立绘图脚本（如 [tools/neural/plot_training.py](../tools/neural/plot_training.py)）读取 `metrics.json` / 测试结果后直接写回同一实验目录下（如 `training_curves.png`、`figures/`）；
- 每轮有效调参/对比实验结束后，在对应分支 `experiment_records.md` 中更新架构参数、数据集、误差指标、结论与产物路径。
