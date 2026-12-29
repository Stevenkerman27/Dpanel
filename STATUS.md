# 项目状态

更新：2026-12-29（分支：`master`，唯一状态入口；历史演变见 `git log`）。

**主线与基线口径（唯一定义表见 [docs/README.md](docs/README.md)）**：
- **Track 1（白盒固定尾迹）**：默认主线，也是**唯一锁定的 P3 训练与制标物理基线**（拒收自由尾迹分片、旧贴盘分片与来源不明权重）。
- **Track 2（白盒自由尾迹）**：独立白盒研发（按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 推进），不用于 P3 制标。
- **独立神经模块（`panel/neural/`）**：不属于 Track 1/2 本体，唯一现役特征契约 **`feature_version = "v5"`（`FEATURE_SCHEMA_V5`，`(16, 13, 3)`，`PanelOutlet` 5 通道 `(cp, u_e, phi)`）**。原文档偶见的 `Track 3` 编号已取消（本地多翼 CFD 工具统一称 `S-A RANS/`）。
- **范围冻结与单一环境**：见 [AGENTS.md](AGENTS.md)。

## 当前能力快照

### Track 1：白盒固定尾迹求解器与软核弱穿透耦合（W1）
- **基础与加速已闭环**：P1 Galerkin 弱壁面、`pressure` Kutta（无平方 R-SVD 缩放）、`area` 后缘恢复、3D Göthert 亚声速压缩性（$M \in [0, 0.7]$）、精确多翼 Trefftz `CDi`、`P2-Polar` 扫角复用（`10.14×`：`3.0495 → 0.3007 s`）与物理审计 #1–#8（`7/7`，见 [verification/panel_physics/README.md](verification/panel_physics/README.md)）。RTX PRO 6000（2 线程）GPU-First + 融合 Triton FP64 前/反向核：CRM `check` 6,664 面极曲线 `3.808 → 0.825 s`（`4.62×`），CRM `design` 3,236 面 `frozen_grad 44.977 → 0.844 s`（`53.3×`）、`face_sens 82.655 → 1.096 s`（`75.4×`）。
- **单排近后缘解析领口 + 无网格半无限精确/弥散混合闭合（`W1`, `wake_collision_mode="soft_core_w1"`）**：将每个升力组的物理尾迹网格收缩为紧贴真实锐后缘（`sharp_te`）的**单排短解析 P1 偶极领口**（`~0.11–0.18 c`），下游改为无网格半无限 $C^2$ 混合闭合：无遮挡条带直接在算子层装配虚拟解析远场偶极（与原全长解析尾迹在载荷、$C_p$、`v5` 特征及冻结尾迹伴随上保持 `< 1e-12` 机器精度等价），擦碰/穿体条带平滑过渡为自封闭 Stokes 半无限弥散涡片（$\sigma_{\mathrm{far}} \le 0.16 c$）+ Green 单层弱源耦合 $S_{\mathrm{weak}}(\mathbf{V}_{\mathrm{wall}}\cdot\mathbf{n})$；配合避开背鳍的最短机身贯通切口、三维翼身/挂架 T 型交界角点同段常值环量贯通豁免，以及 `wake_display` 分离隐藏零涡量光滑机身支割线（`root_bridge`），彻底消除了光滑机身上的伪后缘/伸出尾迹与交界处 Kutta 尖峰（`cocoa_1606` `minCp` 从 `-26.42` 降至 `-2.82`，显示尾迹面从 `3,192` 降至 `234`）。本机 `2` 架真实 `COCOANet` + `cases/freeass_showcase` 全部 `13` 族复杂多翼构型 **`15/15 (100%)`** 一次性通过准入与高分辨率近景核查（`te_kinds == ['sharp_te']`，光滑机身零伪后缘零尾迹片）。
- **不可压先验（`panel_mach = 0.0`）、Option 1 三项根因收口与 160 例跨七库偏差审计**：已落地白化 Levenberg–Marquardt Kutta 阻尼 + 驻点门控 `ftol/xtol`、带符号流向动能正支 Kutta（`forward_branch=True`，消除挂架凹角高迎角倒流伪根，`cocoa_1606 8°` `minCp -105.2 → -5.61`）及 `contour_skin` 4,000 面原生预算按比例重缩放（`6fbb187`，`.58` 七库 14 例端到端复验 `14/14 (100%)` 全过，`cocoa_2337`/`728` 26.7 万面原始 STL 一次通过）。在 `.58` GPU 1 按 `seed=42` 零预筛抽取 **160 例跨七库过拟合集**（`COCOANet` 25 架×4 工况 = 100 例 + 其余 6 库各 10 例，[`study_overfit_optA.py`](tools/neural/study_overfit_optA.py)）：**建网 `160/160 (100%)` 零失败**，严格 L1 求解准入 **`151/160 (94.38%)`**（6 单翼/BWB 库 `59/60`，`COCOANet` `92/100`）；`COCOANet` 25 架整机 **`65/65 (100%)`** 迎角步对保持 $\Delta C_L/\Delta\alpha > 0$ 且与 RANS 同号，七库 $C_L$ 相关系数 $r=0.925\text{–}0.996$，**`150/151 (99.3%)`** 满足 $C_{D,\mathrm{RANS}} > C_{D_i,\mathrm{Trefftz}}$，`COCOANet` 后 40% 尾迹冲刷走廊区白盒 `Cp` RMSE 仅 **`0.2246`**、`minCp = -21.44`（零尾迹穿体尖峰）。
- **紧凑直尾段与推进器作动盘（Conway 1995 闭式解）**：无碰壁直尾段合并三例 BWB + 双翼 6° 最大 `v5` 差 `~5e−10`、载荷差 `<1e−13`；24c 解析延伸核对势相对差 `≤1.1e−13`。滑流面平均作动盘在半模直翼 8 位置 × 4 展向网格 × 无盘/单向/双向 **`96/96`** 通过（带盘当前限 `M=0`，后置/串列缺外部验证）。

### 统一纯几何表面网格（`v22`）与 Web 工作台
- **纯几何六向特征图表面网格器（Gmsh 5.0.0，`rans_smoothing_v22` / `gmsh5_contour_unified_v22`）**：零数据集标签、零 CAD 零件元数据，统一输出 `y >= 0` 开边界水密半模（上限 `4,000` 面），引入量化质量门禁 `G1–G5`（拓扑/零自交/`|V/V_ref-1|<3%`、单元质量 `p95_ar <= 2.35 / max_ar <= 10`、前缘曲率加密与亚面元薄钝后缘收缩 `t_TE <= min(0.45h, 0.025c)`、分层射线内腔粗化、1000× 尺度与乱序严格不变）。本机 **13 族 `freeAss` + 随机多翼 + 3 几何标模 `17/17 (100%)`** 一次性通过 `G1–G5` 并完成高分辨率特写核查（此前自交或体积拒收的鸭翼、T 尾、双尾撑全部达标）；超密 STL（`>26k` 面）增设快速拓扑保真预简化与超预算按比例重缩放。
- **Web 实时入口与 `.58` 七库端到端复验**：`.58` GPU 1 上按新单排领口 + 半无限精确/弥散闭合基线复跑 7 大公开 RANS 数据集（`BlendedNet`、`COCOANet`、`Double-Delta`、`OptiWing3D`、`MF-VortexNet`、`UAV-AID`、`PROWIM`，各抽 2 种子共 14 例）：**`13/14`** 一次性通过（其余 6 库 `12/12` + `cocoa_115_r8` 全过；唯 `cocoa_2335_r8` 物理场已从无软核 `minCp = -61.8` 平滑至 `minCp = -3.66`、`CL = 0.3337`、`pressure_rms = 1.35e-9`，但因单层弱源耦合抬高壁面底板 `wall_over_floor = 6.3` 在 `max_nfev` 停于 `gradient_relative = 1.2e-5 > 1e-6`）；已缓存 `6` 架 `COCOANet` 整机在 `0°/4°` 下 **`12/12 (100%)`** 通过且全部满足 `te_kinds == ['sharp_te']`（`8°` 下 `4/6` 通过，`2/6` 在翼下发动机挂架凹角出现二次 Kutta 负支根）。本机 30 个受影响模块非宏观回归测试 **`286/286`** 通过（1 跳过），白盒物理审计 **`7/7`** 通过。

### Track 2：白盒自由尾迹求解器
- **里程碑与基准**：`P1-1~P1-5`（含 BWB 6,028 面 8/12/16° `3/3`）与 `P2-AMR` 已验收（详见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。自由尾迹显式保留 `wake_collision_mode="deflect"`（`freestream_wake`）初值避障，不混用 Track 1 的 `W1` 软核弱源算子。原六构型 `engineering` −5°~20° 为 **`48/48`**（CUDA `110.31 s`）；`v13` 13 族基准 **`92/182 (50.55%)`**（`1–2` 组 `59/84`, `3+` 组 `33/98`, 单调性 `26/26`, 中位 `24.65 s`）。混合近场+远场涡丝模式（`near_wake_mode`）与 `squire_diffusion` 保留为显式 opt-in 实验开关（默认关闭）。

### 独立 P3 神经模块、采样与本地 `S-A RANS/` 数据
- **跨七库 151 例过拟合容量与尾迹可学习性已验证（`20261229_overfit_optA_v5`）**：在 151 例七库混合集上，生产规模修正头 $F_a$（`hybrid_k3, width=64, 82k` 参数）全集过拟合至 **`CL = 0.0134`（基线 `0.1105`）、`CD = 14.93 cts`（基线 `215.41 cts`, `P95 45.4 cts`）、`CMy = 0.0245`（基线 `0.2747`）、`Cp = 0.1109`、`Cf = 0.00058`、`taps = 0.1261`**（标准 `h1=1.0` 正则组 `CD = 27.53 cts, h1 = 0.497`）；在 `COCOANet` 92 例后 40% 主翼尾迹冲刷走廊区将 `Cp` RMSE 从 **`0.2246` 压至 `0.0976`**，证实 `W1 + v5` 尾迹信息可被 $F_a$ 干净吸收。3 层加宽版面板代理 $\hat{F}_p$（`width=128, layers=3, 412k` 参数）无黏拟合达 **`CL = 0.0203 / CDp = 14.76 cts`**（`COCOANet` `11.90 cts`），经 45 轮 `swap=0.50` 精调后切换偏差 `swapCD = 23.03 cts`、端到端 Fast Mode `CD = 29.96 cts`（尾迹走廊 `Cp = 0.1086`）。详情见 [models/rans_head/experiment_records.md](models/rans_head/experiment_records.md) 与 [models/panel_surrogate/experiment_records.md](models/panel_surrogate/experiment_records.md)。
- **共享五折与批产待启动项**：单一远端工作树 `.58:/mnt/sda/zyx/Dpanel` 已同步最新代码与 `v5` 过拟合检验权重。`public_cv5` 冻结公开 5 库 `16,747` 候选 / `2,175` 实体，整折 `v5` 制标与五折正式训练**待用户确认后启动**。`freeass_balanced_sobol_v1` 已冻结 120 架 / 720 工况计划；本地 `S-A RANS/` `manifest_100_cases.json` 不计入公开五折 `public_cv5`。

## 当前阻塞与未解决问题

1. **批产前两项明确技术边界**：
   - **`W1` 弱源耦合下的隐式几何 VJP 路径**：`compute_exact_panel_load_gradients` 在检测到 `w1_partition` 时当前回退至未批处理的 `_FixedWakeImplicit` 自动微分分支，且内部全牛顿抛光在单层弱源非零壁面残差下会触发步长门限拒收（`status=3`）；不影响无 VJP 的 `public_cv5` RANS 修正头制标，但在启动 `freeass_balanced_sobol_v1` 含形状梯度（VJP）批量制标前需对齐至有约束驻点判据与 3-RHS 批处理伴随。
   - **极少数夹捏涵道狭缝单面负压与多拓扑代理深度需求**：`COCOANet` 约 `8/100` 高迎角/狭缝点未过严格 L1 准入，个别夹捏缝隙存在 `<0.1%` 面积孤立单面高负压（已由 $F_a$ 的 `asinh` 与吸力饱和层平滑吸收）；此外跨七库异构构型联合训练 $\hat{F}_p$ 时，2 层 `width=96` 容量偏紧（`CDp = 39.6 cts`），正式多拓扑代理训练宜升至 3 层 `width=128`（`CDp = 14.8 cts`）。
2. **`public_cv5` 整折制标与五折训练待确认启动**：过拟合检验已通过，待用户拍板是否启动 `public_cv5` 全量五折制标（及是否在全量前对未见整机做 `v5` 尾迹走廊/Uhlman 总压亏损特征留出消融）。
3. **Track 2 多翼自由尾迹碰壁与推进**：`3–6` 组强干扰构型自由尾迹收敛率（`33/98`）仍待专门攻坚（候选方向：`n_wp=1` 领口 + 无拓扑离散涡粒子/rVPM + 面元源阻挡 + Uhlman 有旋压力恢复，严格限不可压/低亚声速）。
4. **本地 `S-A RANS/` 与外部验证遗留**：`A04 2°` 开桨与 `D01 0°/5.5°` 最终窗口失败待复查；后置/串列作动盘缺外部风洞/CFD 参照；`P2-2` 10k+ 规模扩展暂缓；`P2-3` 可微优化闭环待推进。

## 下一步优先级

1. **按用户拍板推进 `public_cv5` 整折制标或未见整机尾迹特征留出消融**：① 若直接推进五折生产，可在 `.58` 双 RTX PRO 6000 上启动无 VJP 的 `public_cv5` 固定尾迹制标与 $F_a$ 五折训练；② 若先测未见整机泛化收益，可在同批 25 架 `COCOANet` 上做 5 折未见整机留出消融（对比现役 `v5` 与补入定常 Uhlman 总压亏损提示）。
2. **修复 `W1` 冻结尾迹 3-RHS 批处理伴随 VJP**：消除 `_FixedWakeImplicit` 在非零弱源壁面残差下的全牛顿抛光误拒，解锁 `freeass_balanced_sobol_v1` 含 VJP 快代理（3 层 `width=128` + `swap`）批量制标。
3. Track 2 自由尾迹 `n_wp=1` 离散涡粒子 + Uhlman 压力恢复评估与本地 `S-A RANS/` `A04`/`D01` 窗口复查（见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。

## 文档入口

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | **Track 1 / Track 2 与独立 P3 模块唯一定义表**及文档索引 |
| [AGENTS.md](AGENTS.md) / [GEMINI.md](GEMINI.md) | 协作环境规范、工程约束 / Gemini 专用校准与[研发判断与自我审查原则](GEMINI.md#研发判断与自我审查原则) |
| [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) / [docs/ROADMAP_P3_NEURAL.md](docs/ROADMAP_P3_NEURAL.md) | Track 2 与白盒收口清单 / 独立 P3 神经模块路线图 |
| [docs/MODEL.md](docs/MODEL.md) · [NUMERICS.md](docs/NUMERICS.md) · [INTERFACE.md](docs/INTERFACE.md) · [VALIDATION.md](docs/VALIDATION.md) | 数学模型、数值实现、接口契约与验证手册 |
| [models/README.md](models/README.md) · [tools/web/README.md](tools/web/README.md) · [S-A RANS/README.md](S-A%20RANS/README.md) | 模型产物库、Web 工作台与本地多翼 CFD 管线 |
