# DPanel 面板代理（$\hat{F}_p$）实验记录

更新：2026-12-31。本目录存放 `PanelSurrogateNet`（复用 `SurfaceOperatorTrunk` 的 No-Token Transolver 及其 $K=3$/梯度/切换一致性增强变体）的所有训练权重（`best.pt`）、指标（`metrics.json`）、日志与可视化图表。

## 20261230_fold0_prod_v5 · Fold 0 五库全量生产级 VJP 代理与冻结 $F_a$ Swap 级联验证（`one_fold_split` 零泄漏）

共用 `runs/fold0_prod_v5` 的 Fold 0 固定尾迹分片（`train=2,551 (vjp=2,441) / val=687 (vjp=659)`, `split=ff1281b05c10c0b6`），配对冻结 `models/rans_head/20261230_fold0_prod_v5/best.pt`：

1. **Stage 3 VJP 预训（`20261230_fold0_prod_v5_vjp`, `w128, l3, 392,737` 参数, `k3=False, vjp_w=0.20, 150 ep`, GPU 0 `~22s/ep`）**：
   - 未见几何末轮（`ep 150/150`）：`cp=0.1071 (main=0.0957) | u_e=0.0330 | CL=0.0150 | CDp=22.29 cts | CMy=0.0241`；
   - **3-RHS 精确 VJP 对齐（`n=659` 未见几何）**：**`vjp_cos(CL/CDp/CMy) = 0.875 / 0.876 / 0.860 | relL2 = 0.431`**（较 `2×` 303 例试点 `0.501 / 0.582 / 0.490` 大幅跃升）。
2. **Stage 4 Swap 一致性微调（`20261230_fold0_prod_v5_swap`, `swap_w=0.35, vjp_w=0.15, lr=5e-4, 40 ep`, GPU 0 `~93s/ep`）**：
   - 未见几何末轮（`ep 040/40`）：**`cp=0.1054 (main=0.0938) | u_e=0.0328 | CL=0.0132 | CDp=23.70 cts | CMy=0.0228 | vjp_cos=0.872 / 0.875 / 0.856 | relL2=0.435`**；
   - **Exact→Fast 切换偏差（`val=687`）**：**`CL=0.0095 | CD=15.74 cts (P95 65.76) | CMy=0.0161 | Cp=0.0587 | Cf=0.000129`**（`fast_risk oob_r2_log_cd=0.436`）；
   - **端到端 Fast Mode（$\hat{F}_p + F_a$，零运行时 DPanel）vs RANS**：总体 **`CL=0.0149 | CD=28.75 cts (P95 112.2) | CMy=0.0234 | Cp=0.1004 | Cf=0.00055 | taps=0.1996`**（紧贴 Exact Mode `25.34 cts`）。
   - | 数据集（`val=687`） | `count` | Fast `CL` | Fast `CD` (P95, cts) | Exact `CD` | Fast `Cp` | Exact `Cp` | Fast `taps` |
     |---|---:|---:|---:|---:|---:|---:|---:|
     | `blendednet` | 374 | 0.0058 | **12.85 (47.1)** | 13.07 | 0.0606 | 0.0593 | — |
     | `cocoanet` | 127 | 0.0401 | **34.37 (96.2)** | 34.35 | 0.1550 | 0.0983 | — |
     | `double_delta` | 116 | 0.0168 | **56.68 (185.2)** | 57.41 | 0.1692 | 0.1683 | — |
     | `mf_vortexnet` | 40 | 0.0129 | **77.74 (217.5)** | 13.86 | — | — | 0.2540 |
     | `optiwing3d` | 30 | 0.0157 | **29.76 (51.2)** | 31.37 | — | — | 0.0941 |
   - **诚实局限**：`mf_vortexnet` 在 Fold 0 仅含 `3` 个几何（`2` 训练 / `1` 验证），纯几何代理对其未见阻力误差退化至 `77.74 cts`（对比 Exact `13.86 cts`），`cocoanet` 表面 `Cp` 亦尚有 `0.1550 vs 0.0983` 差距，需靠全量 Folds 1–4 扩容训练几何数解决。
   - **产物**：`models/panel_surrogate/20261230_fold0_prod_v5_{vjp,swap}/{best.pt, metrics.json}`（已回传本地）。

## 20261230_overfit_optA_320_v5 · 2×（303 例 / 285 精确 3-RHS VJP）Sobolev VJP + 冻结 $F_a$ Swap 过拟合与 5-Fold 未见缩放

修复 `W1` 批量 Sobolev VJP 显存爆炸（`2a835a8`：`88.9 GB → 7.1–15.5 GB`）后，在 `303/320` L1 准入七库集（`285` 例精确 3-RHS VJP）完成 Stage A 过拟合与 Stage B 5-Fold 严格未见几何缩放：

1. **Stage A 过拟合（`is_oof=False`，`w128, l3, 413k` + `350 ep` VJP + `50 ep` 冻结 $F_a$ swap，`runs/studies/overfit_optA_320_v5/overfit_eval_summary.json`）**：
   - 无黏出口 vs DPanel：`cp_rmse=0.2202 (main=0.1649) | u_e=0.0657 | CL=0.0223 | CDp=20.09 cts | CMy=0.0476`；
   - **Sobolev VJP 余弦（`n=285`）**：全集 `0.660 / 0.731 / 0.644 (relL2=0.652)`；6 个单翼/BWB/三角翼库全部 **`0.80–0.98`**（`prowim 0.978/0.946/0.979`、`optiwing3d 0.969/0.954/0.970`、`mf_vortexnet 0.962/0.925/0.937`、`double_delta 0.900/0.885/0.901`、`blendednet 0.899/0.913/0.907`、`uav_aid 0.796/0.827/0.810`）；50 架异构 `COCOANet` 整机（`413k` 参数）为 `0.485 / 0.612 / 0.459 (relL2=0.836)`；
   - 冻结 $F_a$ `swap` 50 ep 精调后 Fast Mode vs RANS：`CL=0.0230 | CD=30.00 cts (P95 86.61) | CMy=0.0477 | Cp=0.1392 (wake_corridor=0.1016) | Cf=0.00057 | taps=0.1358`。
2. **Stage B 5-Fold 未见几何缩放（`1× 151 → 2× 303`，`220 ep`/折，`runs/studies/overfit_optA_320_v5/wake_feature_ablation_oof5.json`）**：
   - 未见 `COCOANet` 无黏 vs DPanel：`CL: 0.0970→0.0616 (-36%)`、`CDp: 81.4→54.5 cts (-33%)`、`CMy: 0.2007→0.1329 (-34%)`、`Cp: 0.3685→0.3168`、`vjp_cos=0.326/0.478/0.298`（全七库 `vjp_cos=0.501/0.582/0.490, relL2=0.806`）；
   - `Fast_Cascade` 未见：全七库 `CL=0.0722 | CD=129.2 cts (1×: 151.6) | CMy=0.1564 | Cp=0.2033`、`COCOANet` `CL=0.0861 | CD=138.7 cts | Cp=0.1977`（证实 ~40 架训练整机仍欠采样，须依赖全量数千几何库）；
   - **耗时备忘**：Stage B 总耗时 `2089.4s` 中 **63%（~22 min，`566–729s/折`）** 耗在 5 折二阶 `autograd` VJP 代理重训；后续纯 $F_a$ 特征消融传 `--surrogate-epochs 0` 即可在 `~6 min` 完成。

## 20261229_overfit_optA_v5 · 151 例跨七库 3 层面板代理与冻结 $F_a$ 切换一致性过拟合验证（`is_oof=False`）

基于 [`tools/neural/study_overfit_optA.py`](../../tools/neural/study_overfit_optA.py) 生成的 151/160 严格准入七库混合分片（含 25 架 `COCOANet` 翼身尾整机 92 例 + 其余 6 库 59 例，`feature_version="v5"`, `incompressible_prior=True`, 5 通道 `(cp, u_e, phi)` + `gamma_te` 后缘势跃监督），系统检验了 `PanelSurrogateNet` 跨七类异构三维构型的容量门槛与双模切换一致性：

1. **容量与步数消融（证伪几何特征死角）**：
   - 2 层窄基线 `20261229_overfit_optA_v5_noswap`（`width=96, layers=2, 166,405` 参数，`250 ep = 2,500` 步，`swap=0`）：单翼库（`OptiWing3D`/`PROWIM`/`MF-VortexNet`）已收敛至 `cp_main = 0.099–0.125, CDp = 7.9–28.8 cts`，但 25 架多部件 `COCOANet` 整机与大迎角 `Double-Delta`/`UAV-AID` 停在 `cp_main = 0.272–0.320`，全集 `CDp = 39.57 cts`、无 `swap` 串联 Fast Mode `CD = 123.56 cts`。
   - **3 层加宽版 `20261229_overfit_optA_v5_w128_l3`（`width=128, layers=3, 412,729` 参数，`500 ep = 9,500` 步，`swap=0`）**：全集无黏载荷误差直降 **`2.7×`** 至 **`CL = 0.0203 | CDp = 14.76 cts | CMy = 0.0318 | cp_main = 0.1712 | u_e = 0.0646`**；其中 92 例 `COCOANet` 整机 **`CDp = 11.90 cts, CL = 0.0201`**，`BlendedNet` `CDp = 11.40 cts`，`OptiWing3D` `cp = 0.0688 / CDp = 7.78 cts`，`PROWIM` `cp_main = 0.0725 / CDp = 4.50 cts`，`MF-VortexNet` `cp_main = 0.0856 / CDp = 11.61 cts`，`Double-Delta`/`UAV-AID` `CDp = 40.19 / 39.08 cts`，证实 `v5` 纯几何特征足以表达复杂翼身尾整机无黏耦合场，多拓扑联合训练宜将代理主干从 2 层扩至 3 层（`width=128`）。
2. **冻结 $F_a$ 切换一致性精调（`20261229_overfit_optA_v5_w128_l3_swap`，`--init-ckpt` + `45 ep, lr=3e-4, swap_weight=0.50`）**：
   - 仅 45 轮精调即将 Exact→Fast 切换偏差压至 **`CL = 0.0155 | CD = 23.03 cts (P95 77.2) | CMy = 0.0326 | Cp = 0.1121 | Cf = 0.00032`**；
   - **端到端 Fast Mode（$\hat{F}_p + F_a$，零运行时 DPanel）vs RANS**：全集 **`CL = 0.0233 | CD = 29.96 cts`（较无 `swap` 2 层 `123.56 cts` 降 `4.1×`、较 3 层无 `swap` `60.44 cts` 砍半，对比无修正基线 `215.41 cts` 降 `7.2×`）`| CMy = 0.0497 | Cp = 0.1523`**；在 `COCOANet` **后 40% 主翼尾迹冲刷走廊区**，Fast Mode vs RANS `Cp` RMSE 达 **`0.1086`**（紧贴 Exact Mode 的 **`0.0976`**）。
   - 产物：`best.pt`、`metrics.json`、`training_curves.png`（本地与 `.58` 已同步，`tools/neural/train_surrogate.py` 新增 `--init-ckpt` 支持热启动切换精调）。

## 20261226_shared_fixed · 与 RANS 头共用固定尾迹分片

读取[同一公开五折清单](../rans_head/experiment_records.md)与相同折号。代理监督来自 DPanel 场、载荷及有效形状梯度，不用 RANS 值替代无黏目标。两模型均拒收含本机多翼的旧库。`public_cv5` 只冻结计划，暂停制标与训练；独立 freeAss 采样不计入 RANS 分母或自动混训。

代理后缘损失与修正头的派生尾迹量共用 `trailing_edge_jump`。监督目标是白盒面心势的相邻共边差值均值，不直接读取白盒节点环量；节点值只作独立校核。新分片指纹 `te_sampling_policy=paired_incident_edges_v1`。旧单面索引只供历史诊断，不能作为新策略的训练分片。详见[同网格对照](../rans_head/experiment_records.md)。

## 20261226_deterministic_fixed · 固定采点与跨机重放

[采集定义与命令](../../docs/ROADMAP_P3_NEURAL.md#dpanel-代理采点固定策略-freeass_balanced_sobol_v1)。本机按累计批数 1 → 2 排样，另起进程一次生成 2 批，比较完整清单（含全部外形和各工况分折）相同。120 架均为 live freeAss，5 折各 144 个前向、24 个梯度计划；两批实际排样角度 −9.88° 到 19.90°，M=0.00957 到 0.69826。完整清单位于实验的 `precompute/fold_plan.json`。

.58 GPU 1 读取同一冻结文件，未调用模板生成器。只在独立 `check/` 目录验证第 1 批第 0 折鸭翼（seed 43）和第 1 折三翼面（seed 62）。各 6/6 前向、1/1 计划形状梯度通过，重启两个进程各识别已完成 6、待算 0。修复每个工况创建独立加载器导致的几何缓存失效；同一几何共享加载器和同一马赫数下的分解。未据两架外推全库覆盖、耗时或精度。

在同一冻结计划的第 1 批，每个几何族取一架，保留六个预排点及计划梯度。`.58` RTX PRO 6000 GPU 1 四进程共 62.9 s，初次 48/72 前向、7/12 计划梯度。T 尾 `s73` 原先 6/6 因跨中线的壁面连接索引类型错误中止；修后原样复跑 6/6 前向、1/1 梯度。合并原分母后的效果是 54/72 前向、8/12 梯度（补跑不是独立样本）。双尾撑 `s99` 仍无法生成无自交壁面，其余部分工况有不可能的压力。产物分开保存在 `batch_readiness` 和 `root_cut_replay`，未混入生产目录。

v15 统一网格器在标准路线均失败后，按同一面数预算试一次保留原表面顶点的简化。`s99` 保持原外形，网格不自交且面积和体积通过原有准则；`endpoint_mesh_replay` 六点全部完成求解，2 点压力准入，计划梯度仍无效，总计 17.1 s。该版使用新指纹，没有把 v14 与 v15 分片混库。前一试点未整体复跑以验收 v15 全部家族。

## 20261226_fixed_synth_smoke · 多翼固定尾迹采样

`tools.neural.build_surrogate_library` 按几何族取样，同一架飞机的迎角、马赫数和可选形状梯度留在同一折。计划检查生成 4 个几何、24 个前向标签位；.58 制标冒烟缩为鸭翼和平尾族各 2 个几何、每架 2 角、一个马赫数，只在 4° 尝试几何梯度。配置和结果在 `models/panel_surrogate/20261226_fixed_synth_smoke`。本机冒烟遇到 PyMeshLab 插件导入的编码异常，不能用于估算制标速度；该实验不验证代理泛化或全库耗时。

上次 CPU 实跑仅第 1 折（2 架），前向 4/4、梯度 2/2；服务器没有 live freeAss，旧诊断使用模板变形，不并入上述生产清单。

## 20261224_track1_v4_fold0_overfit · Track 1 5 通道 `phi` + `gamma_te` + VJP + 冻结 $F_a$ swap 单折过拟合（`is_oof=False`）

- **数据与配置**：`.58` GPU 0，`unified_track1_v4` `fold_0`（`2,609` 严格验收固定尾迹 + `2,609` 有效 3-RHS VJP，详情与分集失败台账见 [rans_head 记录](../rans_head/experiment_records.md)）；`PanelSurrogateNet`（`SurfaceOperatorTrunk` + `K=3` + `FEATURE_SCHEMA_V4 (12,13,3)` + 5 通道 `PanelOutlet(cp, u_e, phi)` + `gamma_te` 监督，`width=96, edge_width=24, 166,213` 参数，`60 ep, batch=32, lr=1.5e-3, vjp_w=0.10 every 2, swap_w=0.25`，配对冻结 `rans_head/20261224_track1_v4_fold0_overfit/best.pt`，`53m06s`）。
- **同折容量拟合结果（`is_oof=False`，非五折 OOF）**：
  - 面板出口 vs 固定尾迹教师：`cp_rmse=0.2382 (main=0.0823) | u_e_rmse=0.0329 | CL_mae=0.0079 | CDp_mae=9.73 cts | CMy_mae=0.0057`；
  - 精确冻结尾迹教师 VJP 对齐（`n=2,609`，非 RANS 梯度真值）：`vjp_cos(CL/CDp/CMy) = 0.9303 / 0.8966 / 0.9321 (relL2 = 0.3880)`；
  - Exact→Fast 切换偏差：`CL=0.00466 | CD=9.32 cts (P95 37.11) | CMy=0.00312 | Cp=0.0498 | Cf=0.00014`；
  - 端到端 Fast Mode vs RANS：`CL=0.00762 | CD=17.92 cts (P95 68.37) | CMy=0.00539 | Cp=0.0752 | Cf=0.00047 | taps=0.1068`（`fast_risk oob_r2_log_cd=0.410`）。
  - 产物：`best.pt`、`metrics.json`、`train.log`、`training_curves.png`（已拷回本地本目录）。
- **Shapley/SAGE 可解释性审计（`fold_0` 分层 `n=256`, `16` 对偶置换 + 精确 $2^5=32$ 分组联盟，[`audit_shapley_v4.py`](../../tools/neural/audit_shapley_v4.py)）**：
  - 数值校验：`eq_diff = 0.00e+00`，精确分组效率误差 `4.55e-13`，逐通道效率误差 `0.00e+00`；
  - 物理主导结构：`surface_normals` 占 `phi` SAGE **`68%`** / `CL` **`65%`** / `u_e` **`43%`** / `Cp_main` **`39%`**；`13/14` 通道在 `Cp_main` 上均为正 SAGE（Top-4：`n_z +0.210`, `sin_alpha +0.076`, `y_rel +0.057`, `n_x +0.038`），`corr(φ(sin α → CL), α) = +0.904`；
  - **诚实局限**：`Mach` 输出 SHAP 与马赫数强正相关（`r = +0.962`，`M>=0.40` vs `<0.20` 幅值比 `1.55×`），但边缘 `SAGE Cp_main = -0.00116`（全 14 通道最小），系 `Mach` 与数据集几何分布耦合且直接回归物理 $C_p$ 所致。产物：`shapley_audit.json`、`fig_shapley_surrogate.png`。

## 当前状态与选型（Stage C 统一五折 `Route D1-Swap v3-Sat` 已验收）

- **正式选型**：**`PanelSurrogateNet v3-Sat`（No-Token Transolver + $K=3$ 折痕感知局部边残差 + 零侧滑正交 `features_v3` + FiLM + Sobolev VJP `--vjp-weight 0.10 --vjp-every 4` + 配对冻结 `Route C v3-Sat` $F_a$ `--swap-weight 0.25` + 零泄露 `fast_risk_monitor`）**（`width=96, edge_width=24, heads=4, layers=2, slices=[16, 8]`，`166,116` 参数，硬壁面切向投影 $\mathbf{u}_e \cdot \mathbf{n} = 0$）。
- **统一五折交叉验证（`12,290` 未见几何 L1 算例 / `12,261` 有效冻结尾迹 VJP，4 大 RANS 拓扑，严格 `fold_k ↔ fold_k` 配对防泄露）**：
  - 面板出口场与载荷 OOF：`cp_main = 0.0549 ± 0.0025`、`u_e = 0.0273 ± 0.0006`、`CL = 0.0048 ± 0.0003`、`CDp = 5.82 ± 0.25 cts`、`CMy = 0.0033 ± 0.0001`；
  - 冻结尾迹教师 VJP 一致性（**注：非 RANS 梯度真值**）：`vjp_cos(CL/CDp/CMy) = 0.9420±0.0037 / 0.9145±0.0014 / 0.9440±0.0032`（`relL2 = 0.3464 ± 0.0064`）；
  - Exact→Fast 切换偏差（5 折）：`CL = 0.0035 ± 0.0002`、`CD = 6.54 ± 0.40 cts (P95 26.66 ± 2.23)`、`CMy = 0.0025 ± 0.0001`、`Cp = 0.0379 ± 0.0010`、`Cf = 0.0001`；
  - 端到端 Fast Mode（$\hat{F}_p + F_a$，零运行时 DPanel）：`CL = 0.00668 ± 0.00057`、`CD = 16.53 ± 1.19 cts (P95 62.3)`、`CMy = 0.00510 ± 0.00062`、`Cp = 0.0809 ± 0.0019`（全 5 折无 `double_delta` 尖峰），20% 回退预算下 `Fast Risk + |Fast-Exact|` 将接受组 `CD MAE` 降至 **`9.98 cts`（`rec25 = 61.8%`, `rec50 = 75.8%`）**；RTX PRO 6000 实测 `b32 = 0.524 ms/例`（`b1 = 16.07 ms/例`），@20% 回退 Exact DPanel 有效延迟 `116.8 ms/例`。
- **历史阶段 3 结论（BlendedNet `30` 未见构型 / `252` 例）**：冻结 $F_a$ 切换一致性将 Exact→Fast 切换阻力偏差从 `10.68 → 4.97–5.06 cts`，18 组真实 OpenVSP 设计模式导数 `dCL/dCD/dCMy cos = 0.854 / 0.903 / 0.997`。
- **20261219_coverage_review**：全量 BlendedNet 验证集 885 工况重放与反例统一见[复审](../../verification/neural/README.md)。

---

## 实验总览

[20261218_pilot_audit](../../verification/neural/README.md)：K=3 + VJP 第 498 轮与修正头串联，双方见过的 16 例切换 CD MAE 18.96 counts；16/16 为梯度可得，7/16 通过自由尾迹 L1。跨模式指标统一存于修正头实验目录。

| 实验目录 | 数据与标签 | 对比变体（`best.pt`） | 关键指标 | 结论与下一步行动 |
|---|---|---|---|---|
| [`20261221_surrogate_v3_sat_cv5`](20261221_surrogate_v3_sat_cv5/) | 同 Stage C 统一五折库（`12,290` L1 / `12,261` 有效冻结尾迹 VJP，严格 `fold_k ↔ fold_k` 配对 `route_c_v3_sat`） | **`route_d1_v3_sat/fold_{0..4}`（`60 ep, batch=64, vjp=0.10 every 4, swap=0.25` + 零泄露 `fast_risk_monitor`）** | **5 折 OOF**：`cp_main=0.0549±0.0025, u_e=0.0273±0.0006, CL=0.0048±0.0003, CDp=5.82±0.25 cts, CMy=0.0033±0.0001`<br>**冻结尾迹教师 VJP 余弦**：`0.942±0.004 / 0.915±0.001 / 0.944±0.003`（`relL2=0.346±0.006`）<br>**切换偏差**：`CL=0.0035 / CD=6.54±0.40 cts (P95 26.7) / Cp=0.0379` | ① 端到端 Fast Mode `CD=16.53 cts / Cp=0.0809±0.0019` 全 5 折无尖峰，@20% `Risk+|Fast-Exact|` 回退接受组 `CD=9.98 cts (rec25=61.8%, rec50=75.8%)`；② 注：VJP 仅衡量冻结尾迹面元教师一致性，非 RANS 梯度真值；③ 下一步：Stage D 构建 25k 多翼合成 DPanel+VJP 库强化跨构型与 `GRASS-plane` 吞吐对标。图表：[surrogate_oof](20261221_surrogate_v3_sat_cv5/route_d1_v3_sat/fig_surrogate_cv5_oof.png)。 |
| [`20261220_surrogate_v3_cv5`](20261220_surrogate_v3_cv5/) | 统一五折库 `unified_cv5_manifest.json`（`12,290` L1 / `12,261` 有效冻结尾迹 VJP，4 大 RANS 拓扑，严格 `fold_k ↔ fold_k` 配对 `route_c_v3`） | `overfit_fold0_surrogate_v3`（`60 ep, batch=32, vjp_every=2`）<br>**`route_d1_v3/fold_{0..4}`（`60 ep, batch=64, vjp=0.10 every 4, swap=0.25`）** | 1 折过拟合：`cp_main=0.0770, u_e=0.0349, CL=0.0084, CDp=9.1 cts, vjp_cos=0.942/0.914/0.945`<br>**5 折 OOF**：`cp_main=0.0539±0.0023, u_e=0.0275±0.0010, CL=0.0048±0.0005, CDp=5.72±0.29 cts, CMy=0.0033±0.0003`<br>**冻结尾迹教师 VJP 余弦**：`0.943±0.003 / 0.917±0.003 / 0.944±0.003`（`relL2=0.345±0.009`） | ① 五折极度稳定，端到端快模式 `route_c_v3_fast`（`CD=15.56 cts, Cp=0.0803`）零尖峰全面优于黑盒 `Route A v3`；<br>② 注：上述 VJP 仅衡量冻结尾迹面元教师一致性，不等同 RANS 梯度真值；<br>③ 下一步：Stage D 构建 25k 多翼合成 DPanel+VJP 库强化跨构型与 `GRASS-plane` 吞吐对标。图表：[surrogate_oof](20261220_surrogate_v3_cv5/route_d1_v3/fig_surrogate_cv5_oof.png)。 |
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
