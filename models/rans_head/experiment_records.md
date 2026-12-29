# Panel → RANS 修正头（$F_a$）实验记录

更新：2026-12-29。本目录存放 `AphynityCorrectionNet` 与对照基线 `DirectAeroNet` 的所有训练实验权重（`best.pt`）、指标（`metrics.json`）、日志（`train.log`）与可视化图表（`*.png`）。

## 20261229_overfit_optA_v5 · Option 1 三项根因修复 + 160 例跨七库 DPanel vs RANS 系统偏差审计与 $F_a$ 过拟合验证

在 `v22` 纯几何网格器 + `W1` 单排领口与半无限精确/弥散闭合（`18192e2`）基础上，先落地 **Option 1 三项白盒与网格根因修复**（`6fbb187`，零经验补丁）：
1. **白化 Levenberg–Marquardt 阻尼与驻点门控 `ftol/xtol`**（[p1_pressure_kutta_torch.py](../../panel/p1_pressure_kutta_torch.py)）：复用既奇异值分解 `Y = U diag(s) V^T` 对全牛顿步未过 Armijo 的步长按奇异模态选择性阻尼凹角小特征值，并将 `ftol/xtol` 早停门控在 `gradient_relative <= 1e-6` 之内，消除单层弱源非零壁面残差在浮点舍入底板前 1 步早停（`.58` 七库 14 例端到端复验由 `13/14 → 14/14 (100%)`，`cocoa_2335_r8` 一次收敛）。
2. **带符号流向动能正支 Kutta**（[p1_pressure_kutta_torch_driver.py](../../panel/p1_pressure_kutta_torch_driver.py)）：`TorchPressureModel(forward_branch=True)` 将流向项写为 $v_x|v_x| + v_y^2 + v_z^2$（正向流 $v_x \ge 0$ 时与 $|\mathbf{v}|^2$ 机器精度一致），全局消除翼下挂架凹角高迎角倒流伪根（`cocoa_1606 8°` 由 `minCp = -105.2` 负支发散恢复为 `nfev=67` 收敛至 `p_rms=8.5e-11, minCp=-5.61, CL=0.3051`）。
3. **`contour_skin` 4,000 面原生预算按比例重缩放与 2D-UV 折痕回退**（[contour_skin.py](../../panel/contour_skin.py)）：按成品预算 `0.90 * MAX_WALL_FACES` 重算缩放并纳入非流形折痕回退（`.58` 26.7 万面原始 STL `cocoa_2337`、`cocoa_728` 一次性通过建网与求解）。

随后通过 [`tools/neural/study_overfit_optA.py`](../../tools/neural/study_overfit_optA.py) 按固定种子 `seed=42` 零预筛抽取 **160 例跨七库分层过拟合集**（`COCOANet` 25 架整机 × 4 工况 = 100 例 + `BlendedNet`/`Double-Delta`/`OptiWing3D`/`MF-VortexNet`/`UAV-AID`/`PROWIM` 各 10 例），在 `.58` RTX PRO 6000 GPU 1 完成制标、6 项物理偏差审计（`runs/studies/overfit_optA_v5/dpanel_vs_rans_bias_audit.json`）及双组 $F_a$ 训练（`feature_version="v5"`, `backbone="hybrid_k3"`, `width=64`, `82,356` 参数，`--cv-mode one_fold_overfit`）：

1. **建网、求解准入与 DPanel vs RANS 系统性偏差审计（分母完整保留）**：
   - **建网成功率 `160/160 (100.0%)` 零失败**（57 架独立几何，含随机抽取的 25 架 26.7 万面 `COCOANet` 原始 STL）；**严格 L1 求解准入 `151/160 (94.38%)`**（`Double-Delta`/`OptiWing3D`/`MF-VortexNet`/`UAV-AID`/`PROWIM` 均为 `10/10`，`BlendedNet` `9/10`［仅 `17.45°` 1 例］，`COCOANet` `92/100`［7 例高迎角残差底板未达标 + 1 例 `cocoa_70 9.96°` 夹捏狭缝单面负压拒收］）。
   - **系统性偏差 100% 符合不可压无黏理论预期**：① `COCOANet` 25 架整机 **65/65（100%）** 迎角步对满足 $\Delta C_L/\Delta\alpha > 0$ 且与 RANS 同号，七库 $C_L$ 相关系数 $r = 0.925\text{–}0.996$；② 高亚声速段（$M \in [0.50, 0.70]$）经 Prandtl–Glauert $1/\sqrt{1-M^2}$ 缩放后，$C_L$ 平均偏差由无压缩欠预测 `+0.0383` 翻回标准黏性减弯量 `-0.0156`（`OptiWing3D` $C_L$ MAE 直降 5 倍 `0.0699 → 0.0139`）；③ **`150/151 (99.34%)`** 满足 $C_{D,\mathrm{RANS}} > C_{D_i,\mathrm{Trefftz}}$（唯一例外 `uav_395 16°` 因 RANS 失速掉升而无黏未失速）；④ `COCOANet` 92 例**后 40% 主翼尾迹冲刷走廊区**（占整机面积 `12.1%`）白盒 `Cp` RMSE 仅 **`0.2246`**、`minCp = -21.44`（零尾迹穿体尖峰；前 60% 局部极端单面 `minCp` 来自夹捏涵道狭缝，99% 面积 `p01_Cp >= -8.88`）。
2. **$F_a$ 七库过拟合能力与尾迹走廊可学习性（`is_oof=False`）**：
   - **纯容量组 `20261229_overfit_optA_v5_h1_0`（`h1_weight=0.0, 250 ep`）**：全集 151 例相对无修正基线（`DPanel + Cf_base`），**`CL` MAE `0.1105 → 0.0134`（`8.2×`）**、**`CD` MAE `215.41 → 14.93 cts`（`P95 = 45.36 cts`，`14.4×`；压阻 `17.31 cts` / 摩阻 `6.90 cts`）**、**`CMy` MAE `0.2747 → 0.0245`（`11.2×`）**、`Cp` RMSE `= 0.1109`、`Cf` RMSE `= 0.00058`、`16,080` 测压孔 `taps` RMSE `= 0.1261`（MAE `0.0531`）。
   - **标准生产正则组 `20261229_overfit_optA_v5_h1_1`（`h1_weight=1.0, 180 ep`）**：在表面残差 $H^1$ 范数压低 `3.7×`（`0.497` vs `1.820`）下仍收敛至 **`CL=0.0193 / CD=27.53 cts (摩阻 5.8 cts) / CMy=0.0353 / Cp=0.1430`**，风险护栏 `oob_r2_log_cd = 0.217`。
   - **`COCOANet` 三分区尾迹走廊学习增益（92 例整机）**：前 60% 主翼/前体 `Cp` RMSE `0.5229 → 0.1282`（`4.08×`），后 40% 非尾迹区 `0.2824 → 0.0909`（`3.11×`），**后 40% 尾迹冲刷走廊区 `0.2246 → 0.0976`（`2.30×`；配对 3 层快代理 Fast Mode 亦达 `0.1086`）**，实证确认单排领口 + `W1` 闭合 + `v5` 洗流特征向 $F_a$ 提供了充足的跨部件干扰信号。
   - **逐库 Exact `F_a (h1=0)` 指标**：`BlendedNet` `CL=0.0040 / CD=7.94 cts / Cp=0.0927`；`COCOANet` `CL=0.0153 / CD=15.31 cts / Cp=0.1107`；`Double-Delta`（`11°–19°`）`CL=0.0081 / CD=25.98 cts (基线 987.0) / Cp=0.1293`；`OptiWing3D` `CL=0.0140 / CD=7.07 cts / taps=0.0884`；`MF-VortexNet` `CL=0.0074 / CD=9.13 cts / taps=0.1564`；`UAV-AID`（含 `21°`）`CL=0.0154 / CD=13.70 cts / CMy=0.0257`；`PROWIM` `CL=0.0125 / CD=21.63 cts`。
   - **新暴露的批产前 VJP 边界**：带 `W1` 弱源耦合时 `compute_exact_panel_load_gradients` 当前走未批处理的 `_FixedWakeImplicit` 分支，且其内部全牛顿抛光在非零壁面残差下会触发步长门限拒收（`status=3`），启动含 VJP 的批量代理采样前需将其对齐至有约束驻点判据与 3-RHS 批处理伴随。

## 20261227_v17_conformal_le_and_m0_teacher · 纯几何内腔剔除、共形前缘加密与 `panel_mach = 0.0` 教师

在独立提交 UAV-AID 预览重构与短弦翼网格修复（`abe4913`，`876/876` 机翼通过）后，针对 COCOANet 贯通涵道拓扑（`364/401 = 90.8%` 完整贯通，仅 `37/401` 封闭/夹捏如 `cocoa_1556`）、前缘锯齿与压缩性负压拒收落地 **Upgrade 1 + Upgrade 2A**（配置版本 `rans_smoothing_v17` / `gmsh5_exposed_skin_v17`）：

- **纯几何内腔剔除与连续根部桥接**（[skin_mesh.py](../../panel/skin_mesh.py)、[automatic_wake.py](../../panel/automatic_wake.py)）：使用 72 向 Golden-spiral 球面光线可见性（`sky_full < 0.28` 或 `sky_up < 0.24`）剔除涵道内壁与环形喷口唇边，零结构化 CAD/部件标签；`_root_cut` 放宽至局部弦长窗口与 `n_x > -0.30`；`_aft_bridge` 同步评估背/腹两侧并按 `arc + 1.8·max|Δx|` 择优。
- **拓扑不变共形前缘二分加密（`skin_conformal_le`）**：替换易在分区边界自交的 PyMeshLab `selectedonly=True` 分区重划网（旧版仅 `13/60` 成功），改为在通过校验的全局网格上预清理 `y=0` 微耳，再沿薄翼前缘鼻部（`n_x < -0.40`）执行 2 轮纯 NumPy Rivara 最长边共形二分 + 守卫投影与切向松弛 + 自交回滚。合成翼身算例中机身面数不变（`819→825`），前缘/翼内中位面积比 `0.329`、前缘/机身面积比 `0.073`。
- **`panel_mach = 0.0` 不可压固定尾迹先验**（[exact_bridge.py](../../panel/neural/exact_bridge.py)、[precompute_engine.py](../../tools/neural/precompute_engine.py)、[backbones.py](../../panel/neural/backbones.py)）：Track 1 固定尾迹默认按 `panel_mach = 0.0` 求解（单几何跨全部马赫/迎角复用 1 次矩阵分解），真实 `mach` 完整输入修正头 $F_a$；`PanelSurrogateNet` 支持 `incompressible_prior=True`。

**`.58` 实测验收（RTX PRO 6000 GPU 1，`--workers 4`，零旧缓存）**：
1. **COCOANet 60 架分层审计**：`60/60` 拓扑守恒且 `max_ar ≤ 30`，**`56/60 (93.3%)` `skin_conformal_le`**（`4/60` 安全回退 `skin_isotropic`），中位 `3206` 面、`p95_ar = 3.15`、中位耗时 `8.25 s`。`cocoa_1571` 最小 `Cp` 由 `-24.46 → -4.51`（上翼面 `p1Cp = -1.99`，前缘 `n=294` 区间 `[-2.77, +0.28]`），`cocoa_2265` 由 `-24.58 → -4.38`（`p1Cp = -2.05`）；主翼与尾翼均恢复全展向连续尾迹（`[-6.35, 6.35]` 与 `[-8.14, 8.14]`），环形喷口假尾迹清零。
2. **多翼 `freeAss` 零误剔除抽查**：`box_joined_wing`、`twin_boom_bridge`、`three_surface_layout`、`t_tail_layout` **`4/4`** 通过（`2354–3522` 面，`max_ar = 14.4–25.4`），外部升力尾迹全部保留。
3. **无缓存 `v17` 267 例批量试点（Benchmark C，`fixed_batch_readiness_v17_m0`，折 0 & 2，未启 VJP）**：**`267/267 (100.0%)` `fixed_completed`**，总耗时 **`215.6 s`**（旧版 `161/267`，`362.1 s`）：BlendedNet `123/148 → 148/148`、COCOANet `28/40 → 40/40`、Double-Delta `0/27 → 27/27`、MF-VortexNet `7/39 → 39/39`、OptiWing3D `3/13 → 13/13`。抽查分片确认真实使用新网格（`cocoa_704=3195f`、`cocoa_790=3293f`、`cocoa_2239=3468f`、`cocoa_2283=3012f`，`panel_mach=0.0` 且保留真实 `mach`）。
4. **跨网格扰动稳定性（Benchmark B，`cocoa_stability_v17_m0.json`，7 架 × 3 档 × 2 改形，`M=0.0`）**：**`42/42`** 有限通过；`cocoa_704`、`790`、`1571`、`2265` 达成 **`12/12`** 全展向连续桥接与物理一致响应（`ΔCL > 0`、`ΔCM_y < 0`）；全集 21 对为 `ΔCL > 0: 17/21`、`ΔCM_y < 0: 18/21`（`r0=21/21`、`r1=20/21` 全展向）。**已知剩余边界**：`cocoa_150`（`0.9/0.8` 档）、`cocoa_158`（`0.9` 档 `skin_isotropic` 回退）与封闭涵道离群例 `cocoa_1556` 在独立重划网间仍发生偶发根桥切换。

**全量 5 折 `16,747` 例生产仍保持暂停，待用户审阅确认后启动。**

## 20261227_fixed_batch_readiness · 固定尾迹批量试点

`.58` 的 `fixed_batch_readiness/pilot1` 使用 `tools.neural.build_track1_cv5` 正式入口，冻结清单，限制每折几何实体数（`--max-geometries-per-fold 15`），折 0、4 个制标进程和 4 个网格准备进程。没有启用形状梯度。RTX PRO 6000 GPU 1 端到端 362.1 s（含建网、投影、失败、写盘），82/113 可作为固定尾迹教师。原分母分布：BlendedNet 66/78，COCOANet 14/20，OptiWing3D 2/6，Double-Delta 0/9；最后一个来源仅涉及一架。此折无 MF-VortexNet。约 815 条有效样本/小时；把 113 个候选的进度直接换算到 16,747 个候选约 15 小时，不代表更稀疏几何、更难算例及代理梯度的总工期。31 个失败都由绝对压力检查判定，原 RANS 标签和拒收状态仍留在诊断中。例如双三角翼该架的最强吸力 $C_p=-82\ldots-241$，升力误差约 −0.14 至 −0.22，力矩误差约 +0.23 至 +0.44，不能靠忽略个别面把该几何计为有效。压力门槛只检查绝对压力为正，不是失速或跨声速模型，也不充当白盒精度判据。

`gap.json`：150/run 1 原皮和成品壁面在近中线中部均有相向壁面，中间通道在最坏处约收窄至 0.01–0.02 m。保持壁面但去掉尾迹，两档最小 $C_p$ 从 −192/−273 变为 −168/−246；同尾迹局部二分增面后为 −293/−289。`quadrature.json`：同网格把积分阶次 3 提至 7 后为 −189/−267。`wall_trace.json`：不可压诊断用现有势场核在面外及面内独立求导，150 最坏面面上 $C_p$ 约 −182，近壁外点约 −103，面内切向速度也没有消失；正常 101 的对应最坏面为 −7.3 / −3.5。壁面势求导放大尖峰，但不是唯一来源；上述对照未支持全局提高积分阶次、继续细分同一成品面或调整尾迹提示作为修复。

折 2 用同一计划追加 154 点，79 个可用：BlendedNet 57/70、COCOANet 14/20、Double-Delta 0/18、OptiWing3D 1/7、MF-VortexNet 7/39。73 个绝对压力不可能，2 个后缘压力闭合失败。折 0 重放只核对计划和分片，零重复求解；折 2 完成后原子发布。两折合计 161/267。三个 Double-Delta 原始几何键都在后部翼尖出现最强吸力（约 98% 纵向位置、99% 半展位置，最差面约为中位面积的 3%）；其中两个键的行为几乎相同，不能作为独立几何证据重复计数。

`wall_collocation_lifting.json`：保持壁面、尾迹、镜像、后缘压力闭合与解析积分核，按面积最小化每个积分点的原始壁面误差，用 QR 保留其目标函数。同解在 150 上把最小 $C_p$ 从 −192.05 提到 −31.17，但仍越过正绝对压力边界，且 $C_{M_y}$ 从 0.446 变为 0.601；101 对照从 −7.62 改为 −5.89，力矩从 1.681 变为 1.527。说明壁面离散是可操作的一环，但不能只看尖峰下降就替换生产解或提供形状梯度。

`delta_tip.json` 和 `delta_closure.json`：两架双三角翼各取 11°、19°，M=0.3。保尾迹固定原壁面拓扑只细分翼尖，峰值绝对量下降约 22%，仍 0/4；全局增加约 27% 的面则普遍加重尖峰。去尾迹峰值大幅下降，但升力只剩约 0.01–0.03（RANS 0.55–0.91）。`potential_jump` 未改善，`signed_speed` 或二次后缘速度拟合减轻峰值，但 4 点仍均未过正压力边界；二次拟合还增大总载荷偏差。保持生产闭合。新启动路径对试点两折仅校验输入与分片，7.9 s、零重复求解；Double-Delta 不再读取当前计划之外的壁面文件摘要来创建工况。

## 20261227_wake_hint · 同一白盒解上的后缘提示消融

在 `.58` 仓根运行 `python -m tools.neural.check_wake_hint --data data/cocoanet --audit models/rans_head/20261226_rans_workflow/cocoanet_full.jsonl --case 150 158 790 101 1545 --scales 1 .9 --angles-per-case 2 --workers 4 --out models/rans_head/20261227_wake_hint/paired.json`。每架取已审计零侧滑工况的最低、最高迎角，保留各自真实马赫数和雷诺数，两档用同一组工况。每点只做一次固定尾迹求解和一次保载荷投影。在同网格、同出口场上比较现有提示、按真实锐边限制支撑的提示，以及不提供提示。配对只改提示源的范围，白盒的接线和压力闭合保留。光滑壁面接线（包括只跨一条边的连接）及翼尖外侧不提供锐边源；结构化翼仍走原逻辑。正侧半模微测 8/8。

默认档初跑 (`first.json`) 10/10，五架的势差配对站数不变，提示源总长度减少约 18%–30%。独立留一整机的线性压力探针统一正则、按面积及整机平权；它是筛选试验，既不是生产修正头，也不代表项目最终精度。默认档局部提示与旧提示相比，单工况压力均方根误差最大变化 0.0047；相对无提示最大变化 0.0020。150 的两点白盒压力均方根误差为 3.98 / 3.19，其他八点为 0.17–0.27；150 对应的整机升力系数差仅约 0.018 / 0.032。面元与 RANS 壁面压力都纳入比较，即使总力接近也不能把局部压力当成已验证信号。

两档复验 (`paired.json`) 20/20，两档同一整机始终整组留出。五种压力探针的逐点误差中位数：纯几何和来流 0.3887；另给白盒压力 0.3766；给白盒派生量但无尾迹提示 0.3619；加旧提示 0.3626；加局部锐边提示 0.3613。局部方式比旧提示改善 13/20，误差变化最大 0.0067；比无提示改善 18/20，最大变化只有 0.0021。个别几何单独退化：例如 150 的纯几何探针中位 0.41，全派生量约 3.72。两档不是独立的 20 架，也没有下洗真值；没有依据更改制标或推理默认。此处不同真实来流同时改变迎角、马赫数和雷诺数，不拿两端的差值当作迎角导数。

**更优先的压力问题**：150 的四点中，最差 1% 有效表面积贡献约 99.3%–99.8% 的白盒平方误差。两档最坏面位于相同的中部近对称面区域（机长约 57%），并非后部压力区；面元 $C_p$ 约 −157 至 −273，而对应 RANS 投影约 +0.23 至 +0.82。所有 20 点的严格投影覆盖不少于 99.68%，配对的 RANS 投影载荷和原壁面积分最大差 $6.3\times10^{-5}$；四点异常仍在全部指标的分母中。保载荷证明积分口径一致，本身不证明点值无误。该局部尖峰不能通过改头部输入的尾迹提示修复，也不能因为升力接近就收入教师库。

**闭合隔离**：150 的 run 1（−7.063°、M=0.244）两档保持同一壁面、后缘和尾迹，改用 `potential_jump` 闭合做诊断 (`pressure_source.json`)。四解均完成；尖峰仍是原面，最小 $C_p$ 为 −192.05→−192.96 / −273.26→−273.56。尖峰附近几个相邻面也异常；最近尾迹距离约 0.17–0.18 参考弦，最近有效后缘站约 0.47–0.49 参考弦。结果排除了仅由压力闭合选择导致的解释，未证明根因，也未排除尾迹的间接影响。下一步在该片外皮同一位置比较原皮与成品面的几何、壁面势变化和局部梯度恢复，复核旁侧正常区域；先不改统一尖后缘判据。

## 20261226_shared_fixed · 后部几何响应与重划网对照

在 .58 的 `models/rans_head/20261226_shared_fixed`，用 `python -m tools.neural.check_fixed_stability --data data/cocoanet --case 150 158 704 790 --scales 1 .9 .8 --angles 4 --workers 3 --aft-probe --aft-incidence 0 1 --out models/rans_head/20261226_shared_fixed/aft_probe.json`；另将 `--aft-incidence 0 1` 换成 `--aft-incidence 1 --frozen-wall`，输出 `aft_frozen.json`。M=0.2，正 y 半模，在外皮 x 范围后 30% 连续改变斜率，z 减去超出起点的 x 距离乘 tan(1°)。不是单独转动尾翼。常规路径 24/24，基网格节点变形 12/12，后者的基网格摘要逐个与原始 0° 变形一致。两种均重新识别后缘、构建固定尾迹。仅开发诊断，不生成分片。

|构型|ΔCL：重新划网 (1 / .9 / .8)|ΔCL：保留壁面连接 (1 / .9 / .8)|
|---|---|---|
|150|−.04969 / .01329 / .14968|.01772 / .01747 / .01343|
|158|.04707 / −.09719 / .05497|.02484 / .02535 / .02815|
|704|.00682 / .02097 / .09049|.02599 / .02493 / .02560|
|790|−.02274 / .02650 / .00738|.02688 / .02505 / .02543|

保持连接时 12/12 的 ΔCL、ΔCL_gamma 为正，ΔCM_y 为负。重划网后 3/4 架跨档变号；150、158 细档后缘组数 3→2，但 790 各档始终 2 组也会变号，不能单归因于组数。后部近水平原皮上按投影面积分层选 256 个探针，仅取最外展向尾迹片的诱导速度，不含束缚壁面或其他翼。704 细档同网格平均垂向速度从 +.0230 到 −.1044，但积分响应仍稳定，近奇异局部值会干扰均值。没有证据将均值当作整翼下洗真值。结论仅限这些外形和扰动；不等于梯度精度或独立 RANS 验证。

**790 的具体分叉**：重新划网时，默认档后部短脊的平滑壁面连接从离中线约 0.281 m 改为跨中线，壁面面数仅 2123→2128，尾迹仍为 2 组；对应 ΔCL 为 −0.02274，按尾迹环量估计的 ΔCL_gamma 同为负（−0.02811）。另两档重划网后未出现该跨中线连接。保留壁面连接并重建尾迹时，三档都保留原短脊连接类别；默认档 ΔCL 为 +0.02688。这个同组数反例说明只看面数或尾迹组数会漏掉连接变化。现有结果不能分摊桥接、尾迹避障和壁面离散的贡献；下一步在同一壁面上只切换这段短脊连接，记录避障和局部压力后再选修法。

**同壁面短脊对照**：`python -m tools.neural.check_fixed_stability --data data/cocoanet --case 790 --scales 1 --angles 4 --workers 2 --aft-incidence 1 --isolate-root inner --aft-probe --out models/rans_head/20261226_shared_fixed/aft790_inner_profiles.json`。两解同一壁面、其余尾迹和势跳量插值逐项一致。只断指定跨中线连接，CL 0.35080→0.33805，按环量估计的 CL 0.35817→0.34265，CM_y −0.77205→−0.72527。后部两压力站承担净升力减少的约 88%。保留的真锐边仍从 y=0.682 m 开始；断桥不会恢复锐边，因此连接本身不是变号的充分解释。

**参考实现与几何预处理对照**：本地 VortexAD 原文及精读（Scotzniovsky 2026，三维源—偶极面元）：Kutta 条件施加在网格上有明确上下壁面对应的后缘。OpenVSP 的 `VSP_Agglom.C` 在粗化时显式转移 Kutta 节点和尾迹起点；WBCAero 本地可核对的是执行程序及输入，输入先定义主翼、尾翼、根弦等几何，不能把它的参数输入搬进外皮入口。开发探针发现 790 的后机身内侧 y<0.3 m 原皮只见约 2 mm 的锐边候选，第一次快速粗化后出现几十条候选；150 同区域原皮无候选，粗化后也出现成段候选。候选不一定进入最终尾迹，计数用于定位钝端被粗化成锐边的阶段。

两例两变形对照：把薄后缘收缩移到原皮（`early_sharp.json`）未收缩任何顶点；跳过第一轮粗化（`single_decimator.json`）虽在 790 默认档和 150 细档恢复正 ΔCL，尾迹分段仍切换，790 基准 CL 偏移 −0.064；仅关闭后置薄后缘收缩（`no_post_sharp.json`）同样改善这两点，但主翼锐边明显碎裂。三项都不作为统一默认。

**否定双侧固定朝向门槛**：按 VortexAD §3.1 的启发，临时要求后缘两侧外法向的 x 分量均正，仅改无标签半模的锐边候选。`aft_both_normals_cross_mesh.json` 与 `aft_probe.json` 的 24 点壁面摘要逐个一致，均有有限输出。两种方法分别有 9/12、11/12 的正 ΔCL；158 的 0.9 档仍为 −0.097，0.8 档改形后后部锐边终点从 y=1.852 m 截短到 1.224 m，且 ΔCM_y 由 −0.102 反为 +0.019。150 与 790 默认档的两个负 ΔCL 虽变正，但 150 未改形 CL 从 0.683 改为 0.612。时间含原始批次的额外外皮探针，不能直接比。独立反例：一片确知尖后缘的半模翼整体绕展向俯仰 8°，旧判据保留原物理附着线，这条新门槛删空整条尾迹。该更改已撤回，几何反例加入回归测试。停用跨段延续的另一项试验也未解决 150、158，并把 790 默认档的 ΔCL 压到接近零，未采用。

**原皮截面对照**：`python -m tools.neural.check_raw_wake_support --data data/cocoanet --case 150 158 704 790 --scales 1 .9 .8 --workers 3 --out models/rans_head/20261226_shared_fixed/raw_ridge_sections_cross_mesh.json`。按当前附着的每段在正侧取样，沿同一原皮截面轮廓，在距离最近点 0.15 和 0.6 个默认网格边长处报告两侧总转角；不使用法向朝向门槛，也不拼接附近的另一个轮廓。24/24 有报告，截面诊断中位 0.14 秒，最大 0.71 秒，不含建网和尾迹。150 与 790 默认档未改形的后部内侧短脊各有三个采点，较长尺度转角分别约 161°–170°、150°–169°。即使原皮逐边检不出离散尖边，此处仍有真实薄端，不能笼统等同于“凭空制造的后缘”。改形后尾迹从同一带宽内的新路径接到中线，y<0.68 m 的 11 个后部连接采点转角均小于 2°，说明附着路径改变到平滑壁面。转角大小不能单独决定薄端是否应起尾迹，或是否应与外侧翼面共用尾迹；连接到平滑机身也可能是合理翼根边界。后续需要先在原皮区分并追踪独立特征，再测试分别继承外侧锐边和内侧薄端的影响。

**继承尾迹的壁面离散对照**：`python -m tools.neural.check_fixed_stability --data data/cocoanet --case 150 790 --scales 1 .9 .8 --angles 4 --aft-incidence 0 1 --refine-frozen-wake --workers 3 --out models/rans_head/20261226_shared_fixed/aft_nested_wall_contact_intervals_consistent.json`。每个原皮独立生成默认档，随后仅按壁面面积加密同一多面体，沿用各自的固定尾迹和附着。旧代码把所有接触站数反推成一个居中接缝，四个未改形细网格算例在镜像势跳配对时报错。现在按各接线的边区间逐段继承，包括单边接线（没有内部接触站）；初始自动识别没有变。版本一致的远端复跑 12/12 完成，基准网格摘要一致，附着摘要逐档不变。150、790 未改形的三档 CL 极差从独立重划网的 0.091/0.051 降到 0.018/0.004；改形后的极差从 0.123/0.012 降到 0.002/0.004。**改形响应却在三档均继承了基准网格的负方向**：150 ΔCL 约 −0.054 至 −0.034、790 约 −0.023，ΔCM_y 均为正。加密只改善同一几何和尾迹下的离散稳定性，不能修正初始尾迹接线切换；初始网格可靠性仍需验收。该对照没有独立 RANS 真值，不能以结果更稳为由开始制标。

**耗时定位**：同目录 `fixed_hotspots.json`，复用上述命令并选 `--case 13 150 --scales .8 --workers 2 --profile`，去掉几何扰动。两例共 47.3/63.2 秒，尾迹构造 35.8/36.1 秒（其中避障 27.6/26.2 秒），面元解 7.1/4.3 秒；150 的表面网格另需 20.5 秒。计时包含 cProfile 开销，嵌套阶段不可相加。试验 `fixed_hotspots_cache.json` 只在单次避障中复用完全相同的壁面接触分类，判定调用数减少 43%/37%，两例的壁面网格摘要、尾迹组与接受状态一致，载荷与压力分站变化低于 3e-14。后测主机高负载，连未改动的表面网格也明显变慢，无法从这次对照确认端到端收益；代码未保留。再做提速应优先以同输入、同进程的避障对照验证收益，并记录接触与尾迹分组，不能从浮点解算吞吐量估算整库时间。

## 20261226_shared_fixed · 固定尾迹翼根复验

**几何修复**：13、704 默认档的短脊同时靠近主、尾翼。旧的传递合并把展向重叠的两翼装进同一组，排序后漏掉主翼跨根间隙。现在同一端只延续一次，按三维距离优先，保留连续多处缺口。失败间隙用实际端点及其镜像标识，避免按 x、y 分箱误伤相邻桥。原方案找不到路径、绕路超限或挤出碰壁时，仅对互为镜像的根端尝试展向单调的最短外皮路径，要求每条边至少一侧壁面法向朝后。局部朝向不能保证下游无遮挡，仍执行既有绕路、迹线、穿壁及镜像检查。固定制标策略 `exclusive_continuations_local_root_v2`，外壁生成和求解容差未改。先导 `cut_screen.json` 把短路径放首选，704 的 0.9 档反而断开，故未采用。

**原生 RANS 对照**：.58 实验目录 `lift_replay.json` → `lift_local_root.json`，原 10 架 84 条按工况名一一对应，均通过。来流、外皮、正侧积分与 STL 原点力矩同下节，用目录值加原始审计的 CL_error / CMy_stl_zero_error 还原参考，工况等权。仅前向开发验证，未做投影、梯度、重训或独立盲测。

|范围|CL 平均绝对差|CM_y 平均绝对差|CL 最大绝对差|
|---|---:|---:|---:|
|全部 84|0.09570 → 0.06754|0.25526 → 0.18866|0.34260 → 0.34260|
|±8° 内 74|0.07683 → 0.06016|0.20329 → 0.16503|0.29882 → 0.21289|

1545 的 CL 平均绝对差 0.1911 → 0.0633，704 为 0.1088 → 0.0638；13 仍为 0.1819，2251 仍有 0.1515。压力阻力为负 11 → 12 条。原生参考不代表每条 CFD 已独立核验收敛。

**跨网格**：按[复现入口](../../verification/neural/README.md#shared-fixed-folds)第一条另写 `stability_local_root.json`，对照 `stability.json`。同构型、分辨率、面数，旧报告未存外壁哈希。30 档中 2251 的 0.8 档仍建网失败。按正侧投影跨度最大的脊线统计跨中线 16/29 → 27/29；13 的默认和 0.8 档未贯通，1637 默认仍另有翼尖碎段。140 → 141/150 点通过；13 两档 8°、704 的 0.8 档 5° 与 8° 非线性失败。完整曲线 26/30，26 条升力单调；有效点 CDi 均正，压力阻力负 12 点。29 张成功建网的每张五角任务（含建网）耗时中位 30.3 s，最慢 13 的 0.8 档 229 s；GPU 1 五进程，部分时间与实际来流重放共享设备，非独占吞吐。

4° 三档齐全的 9 架，CL 极差中位 / 最大 0.0550 / 0.1312 → 0.0527 / 0.0914，CM_y 0.1604 / 0.4787 → 0.1495 / 0.3367，CDi 0.00619 / 0.01774 → 0.00283 / 0.01774。1545 的 CL 极差 0.1234 → 0.0084；158 由 0.0252 增至 0.0660（细档尾部组变化），704 由 0.0354 增至 0.0527。150 虽三档贯通仍有最大极差。六个 freeAss 建网切片按 `test_multibody_carry_over_bridges_stay_local_and_consistent` 的构型和指标并行复查，均保留局部桥，最大流向跨度 0.124 参考弦以内；常规 101 两档均 3 组。未做 freeAss 流场验收。

**拆分影响**：`outer_root.json` 和 `inner_root.json` 各 18/18，0.9 档，3/4/5°，每对外壁指纹相同且其余尾迹未变。以下依次为 13 / 704 / 1545 在 4° 的结果。只断外侧长翼根部，CL 变化 −0.0457 / −0.0433 / −0.0465，压力场面积加权均方根变化是默认 3→5° 响应的 2.74 / 1.83 / 1.62 倍，切向速度 2.53 / 1.56 / 2.26 倍。只断内侧短翼根部，CL 变化 +0.0096 / −0.0404 / −0.0292，压力场比值 0.063 / 0.574 / 0.255。单处改变包含该翼端点、避障响应及全机流场耦合，不能简单相加或外推为修正头收益。

**压力载荷空间定位**（`load_profiles.json`）：按复现入口第一条改用 `--case 150 158 704 790 --angles 3 4 5`。12 张网格与本轮三档复验逐一核对哈希。35/36 通过，704 的 0.8 档 5° 仍非线性失败。网络出口 Cp 沿每条轴的六站压力载荷和与求解器 CL、CD_pressure、CM_y 的最大绝对差均在 4.1×10⁻¹⁵ 内。4° 取每架 CL 最大档减最小档：

|构型|尺寸比例（高升力档 − 低升力档）|全机 ΔCL|x 后两站 ΔCL|y 内两站 ΔCL|
|---|---|---:|---:|---:|
|150|1 − 0.8|0.09138|0.07628|0.11560|
|158|0.8 − 1|0.06602|0.05720|0.04523|
|704|1 − 0.8|0.05273|0.04256|0.05462|
|790|1 − 0.9|0.05146|0.03377|0.03376|

x 后两站的合计权重从机长 60% 处的 0 线性增至 80% 处的 1，之后为 1；其有符号贡献占净差的 66%–87%。150 的内侧增量被外侧部分抵消。两轴是同一压力积分的独立分解，不是按部件积分。下一步区分尾部局部外形、短脊/尾翼连接与主翼下洗变化；不依据这四架修改全局分辨率。

## 20261226_shared_fixed · 薄后缘与共享五折

**物理诊断**：旧网格中部分主翼后缘是间断薄端面，尖脊断成小段，端点零环量反复截断升力。13 号半展 5.55 m 的主翼正侧只剩 1 个内部站；1545 号只剩 2 个。v14 仅在三维外皮自适应路径中，对向下游收拢且小于局部面元尺度的端面，沿已有边合并上下表面，补齐孤立的末端三角；检查对称切面、局部连接和法向、整体拓扑、自交、面积、体积和细长片。没有改 Kutta 条件、载荷定义或求解判据。该近似不适用于解析钝底压力。新网格恢复两架主翼正侧 38、30 个内部站，分别跨 y=0.88–5.54、0.97–4.99 m（含端点）。两架主翼都未贯通翼根桥，根部环量仍是低估的待验证原因。

**开发复验**：重放上一节固定清单中的全部 84 个实际来流，迎角 −7.77° 至 9.77°，用同一原生正侧壁面积分参考。通过 83 → 84；共同 83 条 CL 的 MAE 0.22694 → 0.09417、最大绝对差 1.036 → 0.343；新版全 84 条 MAE 0.09570。13 为 0.575 → 0.182，1545 为 0.502 → 0.191；760、1637、2251 各从 0.027、0.069、0.170 退化到 0.087、0.106、0.200。最大偏差仍为 13 在 9.51° 的 0.750 对 1.092。这是前向重放，不含逐条投影和伴随验收。实测文件为实验目录 `lift_replay.json`；复算使用下方入口加 `--datasets cocoanet --max-geometries-per-fold 2 --folds 0 1 2 3 4`，不传 S-A 源，另设输出，按 case_name 对齐旧分片。

**分折**：`public_cv5/fold_plan.json` 排除本机 S-A，已隔离旧库缺陷与跨声速样本 1,094 条。COCOANet 3,513 项有原生载荷审计，原 CFD 收敛历史未独立验证。2,628 个几何名、2,175 个几何/轨迹标识，均无跨折重复；OptiWing3D 实际坐标重复跨折 1 → 0（837 种）。同轨迹包含多个几何名。计划 SHA-256 前缀 `97b7794927369e5e`，与旧计划逐条核对公开样本元数据及折内顺序一致。这些是开发折，非独立盲测。

|来源|折 0|折 1|折 2|折 3|折 4|
|---|---:|---:|---:|---:|---:|
|BlendedNet|1887|1887|1887|1885|1883|
|Double-Delta|472|471|471|473|472|
|OptiWing3D|168|168|168|167|167|
|MF-VortexNet|114|123|124|123|124|
|COCOANet|703|703|703|702|702|
|计划合计|3344|3352|3353|3350|3348|

旧 `precompute` 首折 763 建网失败（自交、狭长片）。已停止整折求解，只保留旧索引和分片供诊断。新计划尚未制标，禁止将旧 worker 目录直接搬入新库。详见[复现与检查口径](../../verification/neural/README.md#shared-fixed-folds)。

### 固定尾迹：数值成功与物理稳定性分开检查

原始输出在 .58 实验目录 `20261226_shared_fixed`。公开样本以 `public_cv5/fold_plan.json` 为准。旧库按 `audit_fixed_lift._records` 校验 3 份 worker 索引、21 个分片，在旧第 0 折与新第 0 折取 case_name 交集；得到 BlendedNet 60 个几何名的 502 条，全部前向和梯度记录有效。梯度有效仅表示按约定产出，未检验扰动方向。这里只是停机时已写入的有序前缀。整机另取 `lift_replay.json` 全部 10 架，按 `cocoanet_io` 的同名工况还原原生正侧壁面积分与 STL 原点力矩。下表为系数绝对差（每工况等权），各库参考量不同，不能跨来源直接比倍数。±8° 是适用范围分层，不代表真实流场必然附着。

|开发样本|数量|升力平均 / P95 / 最大|俯仰力矩平均 / P95 / 最大|
|---|---:|---:|---:|
|BlendedNet，±8° 内|269|0.0019 / 0.0065 / 0.0138|0.0013 / 0.0039 / 0.0094|
|BlendedNet，±8° 外|233|0.0502 / 0.1807 / 0.2485|0.0197 / 0.0796 / 0.1240|
|COCOANet，±8° 内|74|0.0768 / 0.2090 / 0.2988|0.2033 / 0.6416 / 0.8881|
|COCOANet，全部|84|0.0957 / 0.2921 / 0.3426|0.2553 / 0.8051 / 0.8987|

BlendedNet 27/502 压力阻力为负（−1.232° 至 1.151°，最低 −0.000263），COCOANet 11/84（最低 −0.00952）。训练分片的第二项是压力阻力，不是远场诱导阻力或黏性总阻力；不能拿它直接评价总阻力精度。标准翼的[工程包络](../../docs/VALIDATION.md)不能替代以下自动外皮复验。

**固定来流，改变网格**（`stability.json`）：M=0.2，0/3/4/5/8°，10 架 × 3 档 × 5 角。140/150 通过；2251 的 0.8 档自交/狭长片损失 5 点；13 两档 8°、704 一档 5° 和 8°、1637 一档 8° 未通过非线性求解。25/30 张计划网格有完整曲线，25 条曲线升力均单调上升。140 个有效点远场诱导阻力均正，11 个压力阻力为负。4° 三档齐全的 9 架，逐架跨档极差的中位 / 最大：CL 0.055 / 0.131，CM_y 0.160 / 0.479，CDi 0.00619 / 0.01774。150 号 CL 从 0.665 降到 0.534，1545 号从 0.325 升到 0.449，不能用统一偏置修正。13 号三档 CDi 为 0.0196、0.0103、0.0281。后缘主跨距看似不变的 790 仍有 CL 极差 0.051；翼根不是唯一嫌疑。

**固定外壁网格，切换自动连接**（`joins.json`）：三架 0.9 档，3/4/5° 两路 18/18 通过，逐架网格指纹一致。4° 默认 → 禁止自动连接：

|飞机|升力 CL|俯仰 CM_y|诱导阻力 CDi|
|---|---:|---:|---:|
|13|0.523 → 0.414|−1.200 → −0.881|0.0103 → 0.0277|
|704|0.395 → 0.279|−0.937 → −0.587|0.0075 → 0.0146|
|1545|0.440 → 0.320|−0.731 → −0.439|0.0096 → 0.0166|

观测 `candidate_mesh`、`_aft_bridge` 的调用与返回：1545 默认档先建主翼连接，再因相交排除该间隙重建；704 默认档未尝试跨主翼根连接，两者 0.9 档均连通。断开使原来的连接端变成有限涡片的零环量端点。求解验收只检查**最终给出的**涡片，无法判断是否漏掉物理上应有的连接。控制组同时改变主尾翼及避障，不能据此判定应强制全部连接。应优先从原始外皮识别连续后缘与遮挡，跨分辨率追踪同一连接意图，分开核对未识别、避障失败及端点截断；保留几何安全检查。另查拓扑未变时的局部翼型、扭转和后缘近场恢复。复现见[诊断命令](../../verification/neural/README.md#shared-fixed-folds)。

**同一外壁上的网络输入变化**（`signal_joins.json`）：以上 18 点，v5，派生摩擦基线 Re=3×10⁶。4° 关闭自动连接的场差，除以默认路径下 3° 与 5° 的场差。对每个标量或向量分别取面积加权均方根，速度按三分量向量模长。依次为 13 / 704 / 1545：压力 2.73 / 2.12 / 1.75，切向速度 2.59 / 1.97 / 2.47，扰动势 2.64 / 0.95 / 2.30，摩擦基线 1.78 / 2.36 / 1.52。这里比较幅度，非角度等效或误差估计；连接控制组同时影响主尾翼。它说明该处离散选择足以淹没局部来流变化，不能证明下游训练收益。

**后缘势差传递**：上组 0.9 档、4°、默认连接，13 / 704 / 1545 共 51 / 58 / 51 个正侧站。旧采样取每侧按面编号排序的首项，对应的上下表面分属不同边的站数为 22 / 20 / 21。改为先按物理共边配对，再平均两个相邻边的面心势差。用求解器每组原生环量除参考弦长独立核对（速度归一为 1），逐站 RMSE 0.00366 → 0.00278、0.00452 → 0.00196、0.00426 → 0.00222，合并 0.00418 → 0.00233。控制组关闭连接时，修复后误差仍有 0.01843 / 0.01069 / 0.00388。不能将面心近似当作节点真值。首次复验 1545 的一个翼尖三角形跨两条边，原先要求两侧面数相同误拒 6 点；修正为按边覆盖后重放 6/6 通过。其余两架 12/12。前后 CL 最大变化小于 3×10⁻⁹，仅核对信息传递，未训练。原始 `te_probe.json`，复验 `signal_paired_edges.json`（13 / 704）、`signal_paired_tip.json`（1545）。

## 20261226_cocoanet_bridge_replay · 先导原分母复验

同 10 架 84 条重放 824.2 s，镜像恢复 55 条、未失去原有 28 条，原对照三载荷分片值完全一致。通过 83 条，另一条非线性失败；与原生半模相比投影整机三载荷最大绝对差分别为 1.47e−5、8.40e−6、7.65e−5。13、1545 两架的面元升力系数绝对值都未达 0.09，对比原生 RANS 的平均绝对差分别为 0.575、0.502。先核对升力面识别再判断能否用于生产；保留在开发试训分母内。

多部件批次的空面元在分组回填后弦长为零，导致取对数及弦向归一化无效，污染域外检测。改为只在填充位采用单位分母，复用同一组分片，未改协方差算法。服务器 `padded_batch_head`：8 架 65 条训练、2 架 18 条验证，12 轮末 CL/CD/CMy MAE 0.0997 / 52.1 counts / 0.1713，域外提示 72.2%，风险提示 100%。与首轮留出集不同，不比较为模型进步。命令同[复验](../../verification/neural/README.md#external-rans)，增加 `--grad-probe-every 20`。

## 20261226_cocoanet_fixed · 外部现成 RANS 首次入训

.58 上用 10 架飞机的 84 个已有工况；28 条、3 架完成固定尾迹配对，另 56 条因左右尾迹切口不配对被拒收。分片重放耗时 543.3 s，含失败、投影和进程调度，不外推整库。没有重算 RANS。首轮载荷来自正侧原生表面，以 STL 原点计矩；原 CFD 收敛历史未独立验证。

10 工况、4 轮同几何连通性试训通过。严格按整架飞机划分的先导试验用 18 条 / 2 架训练，10 条 / 1 架验证，12 轮。验证全部触发域外提示；第 10 / 12 轮阻力 MAE 分别为 90.6 / 124.2 counts，每 count 为 0.0001 的阻力系数。这证明流程可运行，样本不足以确认泛化。原始实验目录含 `pilot_data`、`same_geometry`、`pilot_head` 和日志。桥接修复在独立目录 `20261226_cocoanet_bridge_replay` 用同样 84 个候选重放，分片以新指纹隔离；命令见[外部数据复现](../../verification/neural/README.md#external-rans)。

## 20261226_fixed_wall · 统一网格与固定尾迹制标

本机 RTX 5060 装配 / CPU 求解，A04、D01 两折并行。8 条既有导出、5 条 RANS 通过独立审核（其余 3 条未达到求解收敛），5 条固定尾迹通过，其中 D01 两条曾因自由尾迹碰壁无法配对。A04、D01 分别用 1,866 和 1,997 个正侧面元；训练目标网格由统一入口从归档外皮重新生成。生产复用审核投影和同几何同马赫数的固定尾迹分解，各工况不继承上一角的非线性初值。

首次固定尾迹求解约 2.74–2.75 s，其后约 0.05–0.06 s/角；整折运行约 8.9/11.6 s（各含建网、审核和投影，不含 VJP；双折并发）。严格法向匹配覆盖面积四舍五入为 100%，保载荷修正的表面压力面积加权 RMS 为 0.018–0.025；这不是局部场精度验证。A04 的 8° 开关桨组使用相同网格和相同无桨白盒场，仅开桨有额外滑流输入。D01 −2.5° 白盒 CL −0.072、RANS +0.055；+3° 两者均升高。保留白盒偏差，不能用制标成功率代替代理精度，也不能从两架飞机推断整库吞吐。

复现：沿用下节 A04/D01 制标命令及环境，输出到新实验目录，两折并行。本次产物位于 `models/rans_head/20261226_fixed_wall`。

**修正头连通性及 D01 未见几何探针。** A04 的 3 个工况以 `--cv-mode one_fold_overfit --fold 3 --feature-version v5 --epochs 8 --batch 3 --width 32 --device cpu --grad-probe-every 4` 训练，D01 未用于训练、选择检查点或标定。一次离线评价 D01 的 2 个工况（`correction/d01_holdout.json`，含权重和分片清单校验）：相对修正头的物理基线，CL MAE 0.168→0.154、CD MAE 203→87 counts、CMy MAE 0.276→0.230；但 −2.5° 的 CL 仍异号，修正后 −0.098，RANS +0.055，且比物理基线差。两个工况都触发训练域外提示。这是工作流连通性和一个反例，不能作为泛化收益证据。

**梯度记录。** 现有乘子以与批次损失相同的分母更新：测点按有效工况计数，点数另记。抽样从共享输入层记录带权梯度的大小与方向，不增加每步的反传开销。A04 第 1 轮首批共享层梯度为零，与残差头零初始化相符；第 5 轮首批，压力 0.147、摩阻 0.295、整机载荷 2.398（约 16 倍于压力），分量以阻力及力矩为主。仍未校准任务权重，先积累分来源样本，再在同等预算和未见几何上判断是否需要改权重。

## 20261226_rans_workflow · 多翼实数连通性（非泛化测试）

外部数据审计（.58 同名目录）：`cocoanet_full.jsonl` 为 3,513 条逐工况载荷，`cocoanet_topology_mesh.jsonl` 为 401 份几何的源拓扑与统一网格结果，`cocoanet_summary.json` 校验两份清单的分母并汇总。实验时旧入口建网 0/401，后续统一外皮入口已达 401/401；外部数据未进入本节训练。详见[全量复核与复现命令](../../verification/neural/README.md#external-rans)。

输入：本机 D01 主清单、A04 两个试验清单。8 个真实导出中最终窗口合格 5 个，分属 2 架。D01 两个合格角的自由尾迹均为 `blocked_wall`（合计约 88 s）；按已审计 RANS 可用，进入非蒸馏 Direct 一轮，标准配对加载拒收。A04 三条自由尾迹均成功（合计约 118 s），完成修正头一轮。8° 同网格、同机体面元压力，开桨盘特征非零，关桨为零。非零 Mach 不把盘塞进白盒；v5 须显式携带滑流。小样本跳过风险拟合，未评估跨构型精度、速度目标或权重策略收益。

下列为 PowerShell 复现命令（项目根；选空闲卡，线程按 AGENTS.md 限制；复验使用新输出目录）。每次只指定一折的已完成单构型，其余未求解不计成功。训练均为 CPU 单轮 `one_fold_overfit`，指标不作外推。

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:CUDA_VISIBLE_DEVICES='0'
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B -u -m tools.neural.build_track1_cv5 --data-root "S-A RANS" --out models/rans_head/20261226_rans_workflow/fold0 --folds 0 --workers 1 --mesh-workers 2 --sa-source "S-A RANS/manifest_100_cases.json" "S-A RANS/results" --sa-source "S-A RANS/pilot_propon/manifest_A04_propon.json" "S-A RANS/pilot_propon/results_propon" --sa-source "S-A RANS/pilot_propon/manifest_A04_propoff.json" "S-A RANS/pilot_propon/results_propoff"
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B -u -m tools.neural.build_track1_cv5 --data-root "S-A RANS" --out models/rans_head/20261226_rans_workflow/fold3 --folds 3 --workers 1 --mesh-workers 2 --sa-source "S-A RANS/manifest_100_cases.json" "S-A RANS/results" --sa-source "S-A RANS/pilot_propon/manifest_A04_propon.json" "S-A RANS/pilot_propon/results_propon" --sa-source "S-A RANS/pilot_propon/manifest_A04_propoff.json" "S-A RANS/pilot_propon/results_propoff"
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B -u -m tools.neural.train_direct --unified-manifest models/rans_head/20261226_rans_workflow/fold0/unified_cv5_manifest.json --cv-mode one_fold_overfit --fold 0 --feature-version v5 --epochs 1 --batch 3 --width 32 --out models/rans_head/20261226_rans_workflow/direct --device cpu
C:/Users/zyx20/anaconda3/envs/myml/python.exe -B -u -m tools.neural.train_correction --unified-manifest models/rans_head/20261226_rans_workflow/fold3/unified_cv5_manifest.json --cv-mode one_fold_overfit --fold 3 --feature-version v5 --epochs 1 --batch 3 --width 32 --out models/rans_head/20261226_rans_workflow/correction --device cpu
```

<a id="rans-gradient-probe"></a>

### A04 修正头：各监督项的梯度回放

只读复用本节 `correction/best.pt` 和 `fold3/shards/fold_3/shard_0000.pt`。核对权重、分片和清单 SHA 及实验数据指纹；旧版 `rans_smoothing_v12`，一个几何、3 个工况、无稀疏测点。第 1 轮结束时的模型在训练模式下前向一次，不执行参数更新。乘子每 5 轮更新，尚未触发，超出容差的二次惩罚仍有效。

按保存的乘子和训练权重重建目标，核对各项之和。对每项分别用 `torch.autograd.grad` 取裁剪前参数梯度的 L2 范数；共享层按 `preprocess`、`placeholder`、`blocks` 统计。三个载荷分量沿用原始有效通道总数和合并损失的链式系数，核对三个分量的梯度向量和等于载荷梯度。分量行仅解释合计，范数不能相加。

| 监督项 | 共享层 | 整个修正头 |
|---|---:|---:|
| 表面压力 | 0.1820 | 2.2471 |
| 切向摩阻 | 1.0843 | 6.9810 |
| 整机载荷合计 | 7.2278 | 90.0091 |
| 其中：升力 | 0.7888 | 7.7163 |
| 其中：阻力 | 5.4826 | 74.0887 |
| 其中：俯仰力矩 | 3.4969 | 31.3762 |
| 修正量与平滑约束 | 0.0215 | 0.3373 |
| 总目标（含切片均衡） | 7.2388 | 91.5322 |

压力、摩阻、载荷原始损失约 0.0145、0.0217、0.0425，但共享层载荷梯度约为压力的 40 倍。摩阻与载荷方向余弦 −0.158，阻力与总方向余弦 0.861。全局裁剪到 2 保留相对比例。此结果仅说明单批次的局部优化压力，不能推出 AdamW 实际更新占比、全库长期失衡或未见构型误差。

独立的计数问题（此批无测点，不能解释上述比例）：[测点损失](../../panel/neural/sensors.py)按主插值面聚合再按有效案例平均，[乘子更新](../../tools/neural/train_correction.py)却按有效点数汇总批次均值。应把点数覆盖与损失分母分开。后续固定分折和更新预算，按来源、几何与训练阶段抽查分项梯度、方向冲突、有效案例和裁剪频率；对比采样与调权方案时同时看未见几何的局部场、载荷尾部误差和训练耗时。

## 20261224_track1_v4_fold0_overfit · Track 1 固定尾迹 + DRY `SurfaceOperatorTrunk` + `features_v4` 单折过拟合（`is_oof=False`）

- **数据口径（`.58` GPU 0，`build_track1_cv5.py`，`wake_mode="fixed"`，`dpanel_solver_v7`，未放宽任何判据）**：
  - 4 大公开亚声速 RANS 池化零泄漏五折（`13,234` 洁净例）；本实验**仅生产并训练 `fold_0`**（计划 `2,641` 例）：严格验收 **`2,609 / 2,641 (98.79%)`**、**`valid_vjp = 2,609 / 2,609 (100.0%)`**。
  - 分集接受率：`blendednet 1,887/1,887 (100.00%)`、`optiwing3d 168/168 (100.00%)`、`double_delta 457/472 (96.82%)`（`9` 例 `dd_182100-5WA` 原始 SU2 VTU 折叠隔离至 `mesh_failures.json`；`5` 例 $\alpha=18^\circ\text{–}19^\circ$ `max|Cp|>500`；`1` 例 `dd_19240101YI_a12` `opt_ok=False`）、`mf_vortexnet 97/114 (85.09%)`（`17` 例 `pressure_kutta_rms~1e-13` 但严判 `gradient_relative<=1e-6` 未过，`16` 例集中于 `mfv_delta_sw75_naca0010`）。
- **配置**：`hybrid_k3` + 共享 `SurfaceOperatorTrunk` + 单 GEMM `NoTokenPhysicsSlice` + `FEATURE_SCHEMA_V4 (12, 13, 3)`（`width=96, edge_width=24, heads=4, layers=2, 171,972` 参数，`60 ep, batch=32, lr=1.5e-3, h1=0.05, balance_temp=0.5`，`17m07s`）。
- **同折容量拟合结果（`is_oof=False`，**非**五折未见几何 OOF 泛化）**：
  - 总体 vs 固定尾迹基线：`CL 0.0397→0.00565`、`CD 229.1→13.50 cts (P95 48.76, p=13.25/f=3.12)`、`CMy 0.0458→0.00418`、`Cp_rmse=0.0614`、`Cf_rmse=0.00045`、`taps_rmse=0.0860`、`ood=4.68%`、`risk_25=21.43%`（`oob_r2_log_cd=0.387, scale=2.112`）、`shock=1.34%`。
  - 分集：`blendednet (1887)` `CL=0.0039 / CD=10.9 (P95 44.9) / Cp=0.0533`；`double_delta (457)` `CL=0.0106 / CD=26.3 (P95 68.0) / Cp=0.0948`；`mf_vortexnet (97)` `CL=0.0040 / CD=11.8 (P95 42.0) / taps=0.1002`；`optiwing3d (168)` `CL=0.0131 / CD=9.4 (P95 23.7) / taps=0.0772`。
  - 对比 Stage C Free-Wake `v3` `fold_0` 过拟合（`2,452` 例，`CD=13.7 cts, P95=55.3`）：固定尾迹 `v4` 多纳入 `157` 个高难算例且 `CD P95` 降 **`6.5 cts (-11.8%)`**。产物：`best.pt`、`metrics.json`、`train.log`、`training_curves.png`（本地已同步，挂载 Web UI Track 1）。
- **Web UI `design_crm [track1]`（$M=0.0, \alpha=4^\circ, Re=3\times 10^6$）零样本诊断**：`cp_rans_head`（`[-0.71, +1.04]`、`CL_head=0.2440` vs Track 2 自由尾迹 `0.2481`）与平板基准 `cf_base`（中位 `0.00256`）均正常；摩阻残差 `delta_cf` 偏高（中位 `0.0160`、`CD_friction=0.0885`），根因确认为零样本多部件 OOD——`design_crm` `6.2 c_ref` 圆柱机身导致 `log(c_loc/c_ref)=+1.83`（相对 `fold_0` 单翼/BWB 均值 `-0.41±0.49` 偏离 **`+4.56σ`**），且 `M=0.0` 偏离 `-2.30σ`，并非推理链路缺陷；该现象直接印证补充 `S-A RANS/` 多翼含机身算例五折数据的必要性。
- **Shapley/SAGE 可解释性 + 马赫数可压缩性边界审计（`fold_0` 分层 `n=256`, `12` 对偶置换 + 精确 $2^8=256$ 分组联盟 + `80` 例 `M=0 vs Göthert` 对照，[`audit_shapley_v4.py`](../../tools/neural/audit_shapley_v4.py)）**：
  - 数值校验：`eq_diff = 0.00e+00`，分组与逐通道效率误差均为 **`4.55e-13`**；
  - Top 驱动特征（`CD MAE` SAGE）：① `p_asinh_cp (+63.41 cts, Cp +0.1060, taps +0.0781)`；② `p_ue_out (+44.16 cts)`；③ **新增 `v4` `p_asinh_phi (+41.45 cts, CL +0.0233 全通道第 1)`**；④ `g_psi_crease (+20.86 cts)`；⑤ `g_z_mid (+20.75 cts)`；⑥ `p_psi_sonic (+19.52 cts, Cf +0.00022 全通道第 1)`；⑦ `c_sin_alpha (+15.27 cts)`；⑧ `p_dcp_s1 (+14.64 cts)`；`p_div_s1 (+5.62 cts)`。工况分工：`attached_low_M` 由 `compressibility_mach (35%)` 主导；`high_alpha_12deg` 由 `panel_cp_crossflow (48%) + v4_wake_causal (22%)` 占 `70%`；`bl_recovery_separation` 在 $|\alpha|\ge 12^\circ$（`+5.19 cts`）强于 $|\alpha|<6^\circ$（`+0.09 cts`）**`58×`**；
  - **弱/零通道与负信号诚实记录**：`p_w_wake_cross_n` 在单翼 `fold_0` 严格为 `0.0000`（留给 `S-A RANS/` 多翼）；`p_du_wake_deflect_n (-0.09 cts)`、`p_cp_rec (-0.14 cts)`、`p_stratford (-1.47 cts)`、`g_n_y (-1.56 cts)`、`c_log10_Re (-1.67 cts)`、`p_kappa_aniso (-1.68 cts)` 边缘 `CD` SAGE 微弱/略负；`OptiWing3D (n=39)` 上 `panel_cp_crossflow (-9%)`、`pressure_gradients (-8%)`、`v4_wake_causal (-17%)` 对 `taps_rmse` 为负；
  - **马赫数边界实验（`80` 例，4 个 `M` 分箱）**：`M=0.50–0.70` 上 3D Göthert 较 `M=0` 降 `Cp/taps` 误差 `16.7%`（`0.1254→0.1044`）；`M=0.20–0.35`（锐前缘双三角翼）`Gothert+Sat` 将 `0.802→0.497 (-38.0%)`、`Track 1` 压至 `0.0856`；但**正驻点未收紧**：`cp_stag_cap=2.5` 下 `M=0.50–0.70` 区间 `DPanel max Cp=1.221`、`Track 1=1.299`，高于精确等熵驻点 $C_{p,0}(M)=1.075$（理论线性 Göthert `1/β²=1.412`）。产物：`shapley_audit.json`、`fig_shapley_rans_head.png`、`fig_mach_compressibility_boundary.png`。

## 20261223_stability_codesign · 稳定性与 DRY 协同修复及多翼 VSPAERO 复验

[完整分母、前后对比及复现](../../verification/neural/README.md#stability-codesign)。commits `1da3de9`、`68dc5cb`、`65da733`、`95bdf78`。`.58` RTX PRO 6000 GPU 0（`M=0.2`）：`target=500` L1 & VJP **`27/40 → 30/40`**（常规 `16/16`、BWB `8/12`、多翼 `3/12 → 6/12`、`t_tail_layout 0/4 → 4/4`），含建网/失败/VJP 总耗时 **`637.83 s → 399.19 s`**（`23.62 s → 13.31 s/有效样本`，中位 VJP `0.50 s/例`）；`target=800` 为 **`26/40`**（`701.20 s`）。`7/7` 物理审计与 OpenVSP 3.57.1 多翼 VSPAERO 对照已落盘于本目录（`panel_physics_audit.json`、`multiwing_vspaero.json`、`pro6000_engineering_v2.jsonl`、`local_half_rans.json`、`local_half_solver.json`）。`canard_layout` 自由尾迹（`0/4`）与 `geom_949`（`0/4`）诚实保留为未解项。未启动全量预计算或训练，未生成新权重。

## 20261223_free_geometry · 制标工程复验

[完整分母、配置及复现](../../verification/neural/README.md#free-geometry)。10 个构型 × 4 角，L1 及有限 VJP 各 27/40；三架 BWB 8/12，多翼整机 3/12。未训练，未生成新权重。

## 当前正式选型（Stage C 物理真空饱和 + 零泄露风险护栏五折已锁定）

- **正式修正头主干（Route C `v3-Sat`）**：`Arm B (hybrid_k3)` + **v3 零侧滑 24 通道正交物理特征** + **Kirchhoff 物理真空/吸力平滑饱和（`suction_saturation=True`）** + **零泄露组外 `MahalanobisTrustMonitor` 与 `CalibratedRiskMonitor`**（`width=96, edge_width=24, heads=4, layers=2, slices=[16, 8]`，`170,436` 参数，FP32；旧权重 `suction_saturation=False` 完全向后兼容）。
- **适用范围与科学边界**：统一 5 折交叉验证（`12,290` 洁净亚声速 L1 算例 / `2,165` 几何实体，4 大 RANS 数据集全量池化）中，`Route C v3-Sat` 彻底根治了 `double_delta` 大迎角无粘尖峰（5 折 `Cp_rmse = 0.0798 ± 0.0013`，折间方差降 **24×**，最差 `fold_4 dd_19240101XC α=19°` 从 **`28.67 → 0.64`**，同时 `CD` 均值仅微升 `+0.26 cts`：`14.06 → 14.32 cts`）；零泄露 `CalibratedRiskMonitor` 在 `20%` 回退预算下将 `Exact` 接受组 `CD MAE` 从 `14.32 → 8.87 cts`、`>25 / >50 cts` 尾部召回升至 **`64.6% / 74.1%`**（vs `Mahalanobis` `24.2% / 24.3%`）。激波护栏同输入分位扫描确认保留 `area_quantile=0.995`（附着误报 **`0.00%`**、全亚声速误报 **`1.37%`**、`754/755` 跨音速联合召回 **`94.91%`**；而 Stage B 旧口径 `max(M_loc)` 虽得 `100%` 召回却把 `40.84%` 亚声速洁净工况误报为激波）。
- **20261219_coverage_review**：只读历史 BlendedNet A/C/D1 冻结权重，复现固定尾迹失败准入、缓存、测点和串列翼部件问题（见[复审](../../verification/neural/README.md)）。

---

## 实验总览

- **20261223_geom_review**：[v9 独立复审与制标预算](../../verification/neural/README.md#v9-review)。本地反例与近壁对照见 `contracts.json`、`geometry.json`、`clearance.json`；.58 同目录 `probe.jsonl` 记录 RTX PRO 6000 自由尾迹与三载荷伴随尝试（共享 GPU，含失败）。未训练或发布权重。

- **20261222_half_review**：[v8 半模独立审计](../../verification/neural/README.md)。仅 CPU 重放与解析对照，无训练。出口 6/6 与直接积分一致；设备路径 5/5 样本压力载荷减半；复制目标开启 VJP 后虚报 CDp 179.73 counts。历史 9.98 counts 属双路线打分放行子集，不能与 20% 回退成本合报。
- **20261222_half_efficiency**：[半模效率复核](../../verification/neural/README.md)。第 0 折配对权重含护栏，RTX 5060，等长 B64 前向 0.89 ms/例；单次共享展向统计的 B1 前向省 16.9%。只测成本，不重新训练或验收精度。

[20261218_pilot_audit](../../verification/neural/README.md)：复核第 197 轮修正头与第 498 轮代理。真实出口修正改善未见构型阻力但升力、力矩退化；原 Phase 0 计时只测随机面心。下表均为历史同集拟合。

| 实验目录 | 数据与划分 | 对比变体（`best.pt`） | 关键指标 | 结论与主要发现 |
|---|---|---|---|---|
| [`20261223_unified_geom_mesher_v9`](20261223_unified_geom_mesher_v9/) | **统一纯几何网格入口 `v9` + 10 构型 × 5 档收敛 + 39 架 13 族 `freeAss` 压测 + 4 项自由尾迹指标**（无批量制标、无训练） | 单一纯几何入口 **`mesh_geometry_universal(Geometry3D)`**（`rans_smoothing_v9` / `gmsh5_unified_geom_v9`）：零非几何标签/DAG/`kink_y`/`declared_te_polylines`/零 `te_bevel`；单翼各向异性展向度量（`1.75`）+ `3` 排后缘领口 + 翼尖加密；多体顺序二元 `occ.fuse` + 逐实体精细 3D 尺寸场 + 纯几何凸脊/垂尾自动尾缘与连续子链裁剪 | **不变性**：5/5 `freeAss` 元数据打乱 **`bitwise_identical=True, wt=True`**；双三角翼自动折点 `0.002% / 0.253%` span<br>**10 构型 × 5 档收敛**：`PROWIM 7.20%→1.30% (p95_AR=3.95)`、`OptiWing3D 1.48%`、`Delta_65 0.00%`、`Delta_75 0.07%`、`Double_Delta 0.20%`、`BWB_033 0.46% (p95_AR=2.98)`、`BWB_949 0.09%`、`freeAss_canard grp=[4,4,4,4,4]`、`box [3,3,3,3,3]`、`ttail [3,3,3,3,3]`<br>**39 架 13 族 `freeAss`**：**`39/39` 水密**（`y0_pinch_edges=0`）、固定尾迹 **`36/39`**（2 例 `twin_fuselage` H 尾封闭框架撞尾迹 + 1 例 `canard_s323` 非线性 Kutta 失败）、`AR>15` 均值 **`0.0417%`**（中位 `0.00%`）、次翼 `ppc` 中位 **`6.73`**（vs `v8 2.60`）<br>**4 项自由尾迹指标**：① `-5°..20°` L1 **`18/36 (50.0%)`**（vs `v8 9/24=37.5%`）；② 涡核 `0.035..0.075` 极差 `0.002%–0.46%`；③ 中位 `freeAss` 剖分 `2.523 s` / 固定 `3.154 s` / 自由 `48.648 s`，RTX 5060 `1508` 半面 `fixed_warm 875.7 ms` / `free_cached 1272.2 ms`；④ 13 族固定 vs 自由 `CL corr=0.8914`（`free 4/12`）<br>**契约与测试**：`audit_half_rans.py` 全过（`span=1.0, area=1.00000002, Dual-P1 res=1.52e-14, perfect_copy=0.0`），pytest **`95/95`** + `14/14` 复测全过 | ① 彻底消除 5 类非几何泄漏，所有数据源与 `freeAss` 共享唯一纯几何入口；<br>② 单翼与多体局部过粗及 `canard` 尾迹组数跳变均已根治；<br>③ 严守用户指令，**未启动任何批量数据集预计算或训练**。图表：[fig1](20261223_unified_geom_mesher_v9/fig1_unified_single_body_v9.png)、[fig2](20261223_unified_geom_mesher_v9/fig2_unified_freeass_13families_v9.png)、[fig3](20261223_unified_geom_mesher_v9/fig3_grid_convergence_10geoms_v9.png)、[fig4](20261223_unified_geom_mesher_v9/fig4_freewake_4metrics_v9.png)；数据：[audit](20261223_unified_geom_mesher_v9/audit_contracts_and_solve.json)、[solver](20261223_unified_geom_mesher_v9/solver_bench.json)、[report](20261223_unified_geom_mesher_v9/v9_robustness_report.json)。 |
| [`20261222_half_exact_envelope_v8`](20261222_half_exact_envelope_v8/) | **P0/P1 半模契约修复 + 精确外包络 + 12 架随机 `freeAss` 验证**（无批量制标、无训练；`fig1` 与 `fig2[1,0..1]` 显式复用修复前 `.58` 5 例缓存样片，解析翼/`OptiWing3D`/`PROWIM`/12 架 `freeAss` 与全部求解均跑在最新本地代码） | 显式 `symmetry_factor` 全链路传递 + `Dual-P1` 统一入口与诚实回退诊断 + `features_v3` 分部件隔离与同前向 `section_stats` 复用 + `Gmsh 5.0.0` 独占隔离模型/线程锁/`y=0` 捏合边翻转 + 精确外包络端盖（`cap_bulge=0.0`、锐尖延拓、圆头厚比等比端盖、领口 `1.25/0.20`） | **`audit_half_rans.py --case all` 全过**：6/6 网格（`rect`/`delta65` × `400/1050/1800`）`span_ratio=1.0`, `projected_area_ratio=1.0`, `pct_ar_gt_15=0.0%`（`delta65 max_ar=10.97/7.44/5.71`, `rect max_ar=5.72/5.66/10.39`）, `watertight=true`, `y0_pinch_edges=0`；`Dual-P1` 与 `unified_db` `diff=0.0`；`perfect_copy` `False/True` 全指标 `0.0`；`tandem` `dx=1.5/3.0` 前翼 `Re_s=253297.53` 完全一致；`caller_model_preserved=true`；`rect_5deg_M025` 6/6 接受且积分与 `state` 差 `<1e-15`<br>**回归测试**：`85/85` 全过（含新增 4 项契约/外包络/会话/`pinch_edges` 单测）<br>**4 项紧凑可视化指标**：① `-5°..20°` 极曲线 `delta65 6/6`, `box_wing 3/6`, `canard 0/6`, `bwb_033(旧缓存) 0/6`（总 `9/24`）；② 锁定参考量加密 `BWB ΔCL=0.0004`, `Canard rc∈[0.035,0.075] ΔCL=0.0131`；③ `BWB -57.6%`（`1.14×`）、`freeAss canard -70.2%`（`3.92×`）；④ 12/12 随机 `freeAss` 水密（`y0_pinch_edges=0, p95_AR=2.05..2.63, K=3..5`），4/4 固定 vs 自由 `CL corr=0.9725`<br>**RTX 5060 单例测速**：`fixed_warm 670.1 ms`、`free_cached 1248.7 ms`、三载荷白盒伴随 `21.71 s` | ① 复审中全部 P0/P1 半模契约、投影分歧、串列翼特征串扰、`Gmsh` 清会话及外包络偏移问题均闭环修复；<br>② 诚实保留 `canard` 高迎角 `blocked_wall` 与旧缓存 `bwb_033` 未达 L1 的原始标记（未筛选）；<br>③ 严守用户指令，**未启动任何批量数据集预计算或训练**。图表：[fig1](20261222_half_exact_envelope_v8/fig1_bwb_half_curv_v8.png)、[fig2](20261222_half_exact_envelope_v8/fig2_deltas_wings_half_curv_v8.png)、[fig3](20261222_half_exact_envelope_v8/fig3_freeass_random_families_v8.png)、[fig4](20261222_half_exact_envelope_v8/fig4_freewake_4metrics_v8.png)；数据：[audit](20261222_half_exact_envelope_v8/audit_contracts_and_solve.json)、[solver](20261222_half_exact_envelope_v8/solver_bench.json)、[4metrics](20261222_half_exact_envelope_v8/v8_freewake_verification_report.json)。 |
| [`20261222_gmsh5_dpanel_codesign`](20261222_gmsh5_dpanel_codesign/) | **5 大 RANS 数据集全量 `1,437` 几何审计**（`.58` 16 核，`Gmsh 5.0.0` `rans_smoothing_v7`）+ **`freeAss` 10 构型多部件机队** + **DPanel `dpanel_solver_v3` 四项自由尾迹工程指标联合验证**（`.58` RTX PRO 6000） | 纯几何特征驱动 **`gmsh5_universal_v7`**（零数据集硬编码，紧正交 `3` 排前缘 / `2` 排后缘结构化领口 + `Mesh.Algorithm=6` Frontal-Delaunay + 多部件 `n_circ=18` 机身均衡背景场 + 跨有限均匀后缘）+ **DPanel 协同优化**（共动系 50 轴符号对齐二次 Bernstein 动态 SAT、`bridge_release` 近壁平均投影、零环量垂尾尾迹自动裁剪、自适应涡核下界） | **`1,437/1,437 (100%)` 全门禁通过（`all_gates_passed=true`, `250.0s`）**：<br>BN `1099/1099` (`med p95_AR 20.62→3.47, worst max_AR 214.6→10.63, >15 0.00%, α=15° LE P90 |ΔCp| -50.4%`)<br>DD `272/272` (`p95 10.02→3.85, max 1155→19.85`)<br>MFV `19/19` (`p95 18.71→2.89, >15 0.00%`)<br>OW `45/45` (`p95 18.33→3.75`)<br>PW `2/2` (`p95 12.41→2.89`)<br>**`freeAss` `10/10` 水密**：`p95_AR=2.05–3.35`, 固定/自由 `CL corr=0.9919`, `Conv. CDp: -455.2→+143.2 cts`, `T-Tail CL: -1.556→+1.130`<br>**四项自由尾迹指标**：① `-5°~20°` 洁净单/盒式翼 `6/6`、`5/6`、`4/6`（全 42 态总 `15/42` L1，42/42 极曲线单调平滑）；② 网格加密 `geom_033 ΔCL=0.0008`、涡核 `rc∈[0.035,0.075]` `BWB ΔCL=3e-5 / Canard 0.0048`；③ 剖分中位 `110 ms`（单体）/ `4.21 s`（OCC 整机），求解中位固定 `1.98 s` / 收敛自由尾迹 `2.4–17.8 s` | ① **彻底根治 `v6` 长中心体 BWB 头尾拉伸、凹折角狭长条、大后掠三角翼领口拉长与 `freeAss` 机身过粗缺陷**，全项目统一到 `Gmsh 5.0.0` 纯几何特征自动定参；<br>② **求解器与网格协同闭环**：共动系 Bernstein 动态 SAT 消除多尾迹 `O(2^18)` 递归卡死（单次 `geometry_audit` 从 `26+ min` 降至 `0.1–0.3 s`），彻底消除常规机负压阻与 T 尾发散；本地非宏观回归 `733/733` 全绿；<br>③ Web UI `8811` 已全量刷新上线 `v7` 网格与 `Cp`，**严格停在人工目视门禁前，未启动 14k/25k 全量预计算**。图表：[audit](20261222_gmsh5_dpanel_codesign/fig_mesh_quality_upgrade.png)、[bwb_zoom](20261222_gmsh5_dpanel_codesign/fig_bwb_junction_v6_vs_v7.png)、[fig1_bwb](20261222_gmsh5_dpanel_codesign/fig1_long_bwb_v6_vs_v7_gmsh5.png)、[fig2_deltas](20261222_gmsh5_dpanel_codesign/fig2_deltas_and_wings_gmsh5.png)、[fig3_freeass](20261222_gmsh5_dpanel_codesign/fig3_freeass_aircraft_gmsh5.png)、[fig4_4metrics](20261222_gmsh5_dpanel_codesign/fig4_dpanel_codesign_4metrics.png)。 |
| [`20261221_universal_mesher_study`](20261221_universal_mesher_study/) | 极端 8:1 BWB 五范式消融 + Dual-$P_1$ 投影 + **5 大 RANS 数据集全量 `1,437` 几何审计**（`.58` CPU 16 进程，`rans_smoothing_v6`）+ **`freeAss` 10 构型多部件机队**（本地 Gmsh 4.15.2 OCC + CUDA `solve_active_wakes`） | 单体：`v5_ring_loft` / `dp_streamline_loft` / `adaptive_collar_isotri` / **`planform_collar_cvt`** / `planform_collar_quad`<br>投影：`v5 7pt-IDW` vs **`dual_p1_conservative_v6`**<br>多部件：`gmsh_occ_clean`（`10` 构型） | **8:1 BWB 消融**：`planform_collar_cvt` `F=2268, med_AR=1.84, p95=3.07, max=7.85, >15=0.00%, val=8`<br>**Dual-$P_1$ 投影**：`RMSE 0.0552→0.0410 (-25.7%), Linf 0.4997→0.4023 (-19.5%), peak_ret 92.9%→96.7%, load_err=9.96e-15`<br>**`1,437` 几何审计（`1,437/1,437 = 100.0%` 有效）**：<br>BN `1066→1099/1099` (`p95 20.6→3.7, worst 12.4, >15 0.17%`)<br>DD `272/272` (`p95 10.0→5.7, worst 7.2, >15 0.01%, pass`)<br>MFV `19/19` (`p95 18.7→4.5, >15 0.00%, pass`)<br>OW `15→45/45` (`p95 18.3→4.8, >15 0.05%, pass`)<br>PW `2/2` (`p95 12.4→4.2, >15 0.00%, pass`)<br>**`freeAss` `10/10` 水密 + 尾迹 + 求解**：`p95=2.33–2.98, >15=0.00%–0.33%, CL=+0.085..+0.925` | ① **按几何族显式选用网格范式**：BlendedNet BWB 与 Double-Delta 均采用 `planform_collar_cvt`（`blendednet_universal_v6_r2` / DD `span=20`），纯大后掠三角翼 `MF-VortexNet` 采用 `dp_streamline_loft`（均 100% 纯 NumPy/SciPy，无 Gmsh 依赖）；多部件 `freeAss` 装配体使用惰性导入的 Gmsh 4.15.2 OCC；<br>② **未启动 14k/25k 全量预计算**，全部 5 RANS 数据集与 10 架 `freeAss` 已接入本地 Web UI `8811` 供目视检查。图表：[paradigms](20261221_universal_mesher_study/fig_meshing_paradigms_ablation.png)、[proj](20261221_universal_mesher_study/fig_rans_projection_v5_vs_v6.png)、[freeass](20261221_universal_mesher_study/fig_freeass_10_aircraft_meshes.png)、[audit](20261221_universal_mesher_study/fig_mesh_quality_upgrade.png)、[bwb_zoom](20261221_universal_mesher_study/fig_bwb_junction_v5_vs_v6.png)。 |
| [`20261221_stage_c_saturation_guards`](20261221_stage_c_saturation_guards/) | 同 Stage B 统一五折库（`12,290` L1 / `2,165` 几何；零样本 `PROWIM n=86`；跨音速激波审计 `754/755`） | `route_a_v3` / `route_c_v2` / `route_c_v3`（Stage B 基线）<br>**`route_c_v3_sat`（Exact, 饱和+零泄露护栏, `170.4k`）**<br>**`route_c_v3_sat_fast`（Fast, 配对 `route_d1_v3_sat`）** | **5 折 OOF（CL / CD / P95 / CMy / Cp mean±std(med, P95) / Cf / taps）**：<br>**`route_c_v3_sat`：`0.00563±0.00064 / 14.32±1.29 / 54.6 / 0.00427 / 0.0798±0.0013(0.0657, 0.168) / 0.00038 / 0.0795`**<br>**`route_c_v3_sat_fast`：`0.00668±0.00057 / 16.53±1.19 / 62.3 / 0.00510 / 0.0809±0.0019(0.0658, 0.169) / 0.00039 / 0.0870`**<br>Risk@20%：`Exact acc=8.87 cts (rec25=64.6%, rec50=74.1%)`；`Fast+Dis acc=9.98 cts (rec25=61.8%, rec50=75.8%)` | ① **彻底消除无粘尖峰**：5/5 折 `Cp_rmse` 全 `< 0.0811`（`fold_4: 0.1461→0.0801`，`std 0.0311→0.0013`），`dd_19240101XC (α=19°)` `RMSE 28.67→0.64`（降 **44.8×**）；<br>② **零泄露选择感知护栏达标**：5 折 `oob_r2_log_cd = 0.380–0.451`，默认 `19.0%` 告警率自动将 `CD` 从 `14.32→9.05 cts`（合并 `23.7%→8.46 cts`）；<br>③ **激波分位同输入审计**：保留 `q0.995`（附着误报 `0.00%`、亚声速总误报 `1.37%`、`754` 联合召回 `94.91%`）；旧 `max(M_loc)` 误报高达 `40.84%`；<br>④ RTX PRO 6000 实测：`Fast b32=0.524 ms/例`，@20% 回退 `116.8 ms/例`（纯 Exact `581.1 ms/例`）。图表：[sat](20261221_stage_c_saturation_guards/fig1_suction_saturation_double_delta.png)、[guards](20261221_stage_c_saturation_guards/fig2_guard_risk_coverage_fallback.png)、[cmp](20261221_stage_c_saturation_guards/fig3_cv5_stage_c_comparison.png)、[surf](20261221_stage_c_saturation_guards/fig_cv5_unseen_surfaces.png)、[polars](20261221_stage_c_saturation_guards/fig_cv5_unseen_polars.png)。 |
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
- **风险与离群诊断**：① 默认 5% 分位马氏 OOD 对 `CD > 25 cts` 尾部召回仍低（`route_c_v3` `8.57%`、接受组 MAE `13.76 cts`）；② `route_c_v3` `fold_4` `mean Cp=0.1461`（中位 `0.0653`）与 `route_c_v2` 全部 5 折 `0.130–0.148` 均源于尖锐前缘 `double_delta` `18°–19°` 无粘 `|max Cp_panel|=265..469`（RANS `3.5–6.0`）漏过 Kirchhoff `alpha_cp`；③ 快模式 `route_c_v3_fast` 全 5 折无尖峰（`Cp=0.0803±0.0022`）。Stage C 已引入物理真空极限平滑饱和与零泄露选择感知护栏并完成复核。

### `20261221_stage_c_saturation_guards`（Stage C：Kirchhoff 物理真空/吸力饱和 + 零泄露 `CalibratedRiskMonitor`）
- **分母与隔离口径**：原始 `14,036` 条 → 活跃五折洁净亚声速 L1 池 `12,290` 例 / `2,165` 几何实体（`blendednet 8,543`、`double_delta 2,335`、`optiwing3d 804`、`mf_vortexnet 608`）+ 外部跨音速激波审计集 `754/755`（1 例为 BlendedNet 面元 L1 失败）+ 外部零样本风洞 `PROWIM 86` 例。`MahalanobisTrustMonitor`（组外 SHA-1 分桶 CV）与 `CalibratedRiskMonitor`（30 维 $C^\infty$ 风险摘要 + 5 折组内岭回归 + `0.75` 共形放大系数）均**严格仅在 4 个训练折上拟合校准，零触碰验证折**。
- **1 折过拟合门禁（`fold_0 = 2,452`, `60 ep, batch=32, h1=0.05`）**：`CL=0.0052 | CD=13.7 cts (P95 55.3) | CMy=0.0039 | Cp=0.0599 | Cf=0.00039 | risk oob_r2_log_cd=0.373`，且 `attached_low_M` 优于 Stage B（`CL 0.00152 vs 0.00162, CD 4.88 vs 5.08 cts`）。
- **5 折 OOF 分数据集与分工况（`route_c_v3_sat`，`60 ep, batch=64, h1=0.20`）**：
  - 逐折表面 `Cp_rmse`：`0.0777 / 0.0807 / 0.0798 / 0.0810 / 0.0801`（均值 `0.0798 ± 0.0013` vs `v3` `0.0905 ± 0.0311` / `v2` `0.1397 ± 0.0077`）；`route_c_v3_sat_fast` 为 `0.0776 / 0.0818 / 0.0812 / 0.0826 / 0.0812`（`0.0809 ± 0.0019`）。
  - 分数据集（`route_c_v3_sat`）：`blendednet` `CL=0.0039, CD=10.93, Cp=0.0675`；`double_delta` `CD=25.00, Cp=0.1248 (med 0.1209, P95 0.173 vs v3 0.678)`；`mf_vortexnet` `CD=30.43, taps=0.0789`；`optiwing3d` `CD=7.05, taps=0.0679`；零样本 `PROWIM` `CL=0.0457±0.0069`（较基线 `0.0732` 降 `37.6%`；阻力 `221.5±40.7 cts`）。
  - 分工况：`attached_low_M (n=3,342)` **`CL=0.0012, CD=4.54 cts (P95 13.1), Cp=0.0341`**；`high_subsonic_M35 (n=3,989)` `CL=0.0064, CD=13.98 cts, taps=0.0728`；`high_alpha_12deg (n=4,308)` `CL=0.0104, CD=29.17 cts, Cp=0.1316`。权衡：较无饱和 `v3` 均值 `CL +0.00039 / CD +0.26 cts / CMy +0.00045 / taps +0.0023`。
- **分项护栏与激波分位同输入审计（`754` 跨音速 vs `3,329` 亚声速附着 vs `12,290` 全亚声速）**：
  - `q0.995`（**保留默认**）：Exact `shock=92.81% / comb=94.91%`、Fast `90.11% / 93.32%`，附着误报 **`0.00%`**（OOD 误报 `0.42% / 0.36%`），全亚声速误报仅 **`1.37% / 1.30%`**；
  - `q0.998`：Exact `97.19% / 97.80%`、Fast `95.44% / 97.16%`，全亚声速误报 `5.36% / 4.96%`；
  - `q0.999`：Exact `98.94% / 99.28%`、Fast `97.24% / 98.33%`，全亚声速误报 `10.70% / 9.91%`；
  - `max(M_loc)`（Stage B 旧评估口径，已统一改为真实运行时入口）：虽达 `100.00%` 召回，但将 **`40.84%` (Exact) / `35.92%` (Fast)** 洁净亚声速算例误报为激波；`dual_q999` 亦误报 `34.43% / 33.06%`。
- **选择性回退 Risk-Coverage（`12,290` OOF，严格 4 折定阈值防泄露）**：
  - Exact 默认操作点：`shock (1.37%) → 14.09 cts (rec25=3.1%)`；`ood (4.96%) → 13.98 cts (rec25=8.3%)`；`risk_25cts (19.0%) → 9.05 cts (P95 31.5, rec25=62.3%, rec50=72.2%)`；`combined (23.7%) → 8.46 cts (P95 29.3, rec25=68.1%, rec50=77.4%)`。
  - 统一 `20%` 回退预算：`Exact Mahalanobis` `13.64 cts (rec25=24.2%, rec50=24.3%)` vs **`Exact CalibratedRisk` `8.87 cts (P95 30.6, rec25=64.6%, miss=35.4%, rec50=74.1%, miss=25.9%)`**；`Fast Mahalanobis` `15.58 cts (rec25=26.2%)` vs `Fast Risk` `10.57 cts (rec25=57.9%)` vs **`Fast Risk + |Fast-Exact|` `9.98 cts (P95 35.2, rec25=61.8%, rec50=75.8%)`**。
  - `Exact Risk @ 20%` 分集/分工况：`blendednet 10.93→5.57 cts (rec25=85.8%, rec50=95.9%)`、`optiwing3d 7.05→5.55 cts (rec25=65.4%)`、`double_delta 25.00→20.12 cts (rec25=34.9%)`、`mf_vortexnet 30.43→25.14 cts (rec25=36.6%)`、`high_subsonic_M35 13.98→8.81 cts (rec25=68.0%, rec50=79.1%)`、`high_alpha_12deg 29.17→25.65 cts (rec25=29.7%)`。
- **RTX PRO 6000 GPU 实测回退延迟**：`Fast b32 = 0.524 ms/例`、`Fast b1 = 16.07 ms/例`、`F_a-only b1 = 13.42 ms/例`、现场 `Exact DPanel free-wake + F_a = 581.1 ms/例`（`blendednet 285.9 / double_delta 1007.0 / optiwing3d 410.4 ms`；预计算 `n=2,452` 实测 `mean 1082.4 / med 648.1 / P95 2947.7 ms`）。@20% 回退有效延迟为 **`116.8 ms/例` (b32) / `132.3 ms/例` (b1)**，较纯 Exact 提速 **~5×** 且将接受组误差降至 `8.87 cts`。

### `20261224_fixed_v4_pilot`（固定尾迹 + 5 通道因果特征 `v4` 配对先导实验）
- **配置与数据口径**（`.58` RTX PRO 6000 GPU 0，`dpanel_solver_v6`）：纯正 `y >= 0` 半模（`half_model=True, symmetry_factor=2.0`），抽取 `optiwing3d=15`、`mf_vortexnet=48`、`double_delta=48`（共 `111` 例单翼/三角翼）+ `14` 例零样本洁净 `freeAss` 多翼整机（6 族）；严格按几何 ID 划分 `train/val/test = 70/16/19`（`25/6/8` 构型）。注：`.58` 仅有旧版 `blendednet/vsp_meshes`、无预导出半模 `loft_meshes`，本先导未纳入 BlendedNet BWB；正式 14k/25k 数据集未启动。产物：[`metrics.json`](20261224_fixed_v4_pilot/metrics.json)。
- **求解覆盖率与耗时**：
  - 固定尾迹（`wake_mode="fixed"`）：**`105/111 (94.59%)`**，中位求解 **`0.909 s`**、中位 3-RHS VJP **`1.940 s`**；`14/14` `freeAss` 多翼整机固定尾迹全过。6 例失败全部为高后掠/大厚度 `mf_vortexnet` 三角翼 `fixed_kutta_failed`（`sw55_naca0024`, `sw65_naca0010`, `sw75_naca0010/0024/4416`）。
  - 对照自由尾迹（高迎角 top-24）：**`24/24 (100.0%)`**，中位求解 **`17.782 s`**（固定尾迹提速 **19.6×**）。
- **正交性与 VIF 审计（单翼 + 14 多翼混合池，28 活跃通道）**：`zero_var_channels = []`，`max|r| = 0.8125`（`g_cos_lam` vs `p_xi_stag`），`max_VIF = 4.707`（`< 12` 阈值；新增 `v4` 通道 VIF 均在 `1.02–2.27` 之间），无冗余特征。
- **配对精度对比（测试集 `n=19`，`epochs=45, batch=16`）**：
  - 基线（固定尾迹 Panel）：`CL=0.0750 | CD=528.2 cts | CMy=0.1332`；
  - `Route C Fixed v3`（`80,820` 参数）：`CL=0.0567 | CD=221.9 cts (p=321.2/f=3.07) | CMy=0.0916 | Cp=0.2492 | Cf=0.00054 | taps=0.1832`；
  - `Route C Fixed v4`（`82,486` 参数）：`CL=0.0504 (-11.1%) | CD=224.6 cts (+1.2%, p=324.7/f=3.13) | CMy=0.0686 (-25.2%) | Cp=0.2602 (+4.4%) | Cf=0.00056 | taps=0.1937`；
  - `Surrogate v3`（4ch）：`cp=0.9008 | cp_main=0.3904 | u_e=0.1441 | CL=0.1327 | CDp=106.9 cts | CMy=0.0892`；
  - `Surrogate v4`（5ch `phi` + `gamma_te`）：`cp=0.9024 | cp_main=0.3886 | u_e=0.1571 | CL=0.1184 (-10.8%) | CDp=101.3 cts (-5.2%) | CMy=0.1166 (+30.7%) | phi_rmse=0.0830 | gamma_te_rmse=0.0366 | gamma_te_corr=0.9321`。
- **零样本多翼合理性与诚实局限**：
  - `14/14` `freeAss` 多翼推理全部有限（`max|Cp|=1.14–12.23`），`canard_layout` 迎角单调（`0°→6°→12°→16°`：`v4_CL = 0.0044→0.0941→0.1574→0.1875`, `CD = 28.2→75.7→210.6→324.9 cts`, `max_w_cross = 0.269→1.341`）；
  - 因训练集仅含单翼标签，跨部件全局门控权重停在近零 `[0.0136, -0.0155]`，符合零初始化设计；小样本（70 例）下 `Route C v4` 的 `CL/CMy` 显著改善但 `CD/Cp/taps` 与 `Surrogate v4` 的 `CMy` 呈中性/略退化，需在纳入多翼 `S-A RANS` 与全量五折库后正式评估。
