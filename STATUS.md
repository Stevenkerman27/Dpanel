# 项目状态

更新：2026-12-29（分支：`master`，唯一状态入口；历史演变见 `git log`）。

**主线与基线口径（唯一定义表见 [docs/README.md](docs/README.md)）**：
- **Track 1（白盒固定尾迹）**：默认主线，也是**唯一锁定的 P3 训练与制标物理基线**（拒收自由尾迹分片、旧贴盘分片与来源不明权重）。
- **Track 2（白盒自由尾迹）**：独立白盒研发（按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 推进），不用于 P3 制标。
- **独立神经模块（`panel/neural/`）**：不属于 Track 1/2 本体，唯一现役特征契约 **`feature_version = "v5"`（`FEATURE_SCHEMA_V5`，`(16, 13, 3)`，`PanelOutlet` 5 通道 `(cp, u_e, phi)`）**。原文档偶见的 `Track 3` 编号已取消（本地多翼 CFD 工具统一称 `S-A RANS/`）。
- **范围冻结与单一环境**：见 [AGENTS.md](AGENTS.md)。

## 当前能力快照

### Track 1：白盒固定尾迹求解器
- **基础与加速已闭环**：P1 Galerkin 弱壁面、`pressure` Kutta（无平方 R-SVD 缩放）、`area` 后缘恢复、3D Göthert 亚声速压缩性（$M \in [0, 0.7]$）、精确多翼 Trefftz `CDi`、`P2-Polar` 扫角复用（`10.14×`：`3.0495 → 0.3007 s`）与物理审计 #1–#8（`7/7`，见 [verification/panel_physics/README.md](verification/panel_physics/README.md)）。RTX PRO 6000（2 线程）GPU-First + 融合 Triton FP64 前/反向核：CRM `check` 6,664 面极曲线 `3.808 → 0.825 s`（`4.62×`），CRM `design` 3,236 面 `frozen_grad 44.977 → 0.844 s`（`53.3×`）、`face_sens 82.655 → 1.096 s`（`75.4×`）。
- **不可压先验试点（`v17`, `panel_mach = 0.0`）**：单几何复用 1 次分解（真实 `mach` 透传至独立 $F_a$）。RTX PRO 6000 GPU 1 无缓存试点（折 0 & 2，267 例真实 RANS，未启 VJP）：**`267/267 (100.0%)` `fixed_completed`、`215.6 s`**（前版 `161/267`、`362.1 s`）。跨网格扰动复验（Benchmark B）：**`42/42`** 有限通过（`ΔCL > 0: 17/21`, `ΔCM_y < 0: 18/21`；边界例 `150` 细档、`158` 0.9 档与 `1556` 仍存在桥接切换）。
- **紧凑直尾段与远场核对**：已接入保留首段与弯折段的直尾段合并（冻结尾迹半翼形状伴随对照通过），三例 BWB + 双翼 6° 对照尾迹面数减至 1/3，最大 `v5` 差 `~5e−10`、载荷差 `<1e−13`（两进程单次计时：两例 BWB 快 ~27%、一例慢 ~17%、双翼快 ~46%）。24c 延伸段解析与显式场核对（384 点）总尾迹势相对差 `≤1.1e−13`、诱导速度 `≤3.6e−15`（尚未重解载荷或检验动态输运）。
- **推进器作动盘（Conway 1995 闭式解）**：直接带盘求解、分片写回、冻结工作点形状梯度与混批已在合成半翼验证；改用滑流面平均后，半模直翼 8 位置 × 4 展向网格 × 无盘/单向/双向 **`96/96`** 通过（前置盘增量收窄至 `+0.045～+0.051`；单后盘轴向入流 `0.976`、串列后盘 `1.345`）。旧面心取样版 PROWIM（自由尾迹双向 `ΔCL MAE 0.0058`, `72/72`）与 VSPAERO（`0.7%`）仅作历史参考；后置/串列缺外部验证，带盘当前限 `M=0`。

### 统一轮廓表面网格与 Web 工作台
- **统一网格（Gmsh 5.0.0，`rans_smoothing_v21` / `gmsh5_exposed_skin_v21`）**：纯几何曲率/对壁距离尺寸场（斜率限 `0.2`），半模壁面上限 `4,000` 面、体积误差门禁 `3%`。BWB 三例在 ~3,000 与 3,716–3,748 面均获单组尾迹、初始零碰壁、固定解 `3/3`（两档间 `CL` 最多变 ~1.7%、`CDi` ~4.2%，尚未达到网格收敛）。
- **Web 实时入口（`tools/web`）**：支持本机 CPU/CUDA 与远程 SSH GPU 切换、28 项只读对照克隆、作动盘 3D 滑流预览、取消保留结果、**`track1`/`track2` 在线切换**。自动轮廓目标下限调至 `2,050`，七数据集抽检 `7/7` 通过预览（`2,010–2,241` 面）；STEP `4,000` 目标出 `3,580` 面、`4,001` 被服务端拒收。历史结果随原网格重放；`.58` 当前缺少兼容 `v5` RANS 修正头权重，未验证实时推理误差。

### Track 2：白盒自由尾迹求解器
- **里程碑与基准**：`P1-1~P1-5`（含 BWB 6,028 面 8/12/16° `3/3`）与 `P2-AMR` 已验收（详见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。原六构型 `engineering` −5°~20° 为 **`48/48`**（CUDA `110.31 s`）；新轮廓五构型 −5°/4°/20° 复验 **`11/15`**；`v13` 13 族基准 **`92/182 (50.55%)`**（`1–2` 组 `59/84`, `3+` 组 `33/98`, 单调性 `26/26`, 中位 `24.65 s`）。混合近场+远场涡丝模式（`near_wake_mode`）与 `squire_diffusion` 保留为显式 opt-in 实验开关（默认关闭；历史默认开启对照 `92/182 → 57/182`）。

### 独立 P3 神经模块、采样与本地 `S-A RANS/` 数据
- **仓清理与共享五折（2026-12-27）**：已完成单一远端工作树收拢（`.58:/mnt/sda/zyx/Dpanel`，废弃旧副本，释放 `.58` ~29 GB / 本机 3.2 GB）与旧权重/旧分片清理。`public_cv5` 已冻结公开 5 库 `16,747` 候选 / `2,175` 实体，整折生产**暂停待用户确认**（旧 `precompute` 504 条仅诊断）。历史 `v3-Sat` 五折（`route_c_v3_sat`: `CD=14.32±1.29 cts / Cp=0.0798±0.0013`）与 `v4 fold_0` 过拟合仅作对照，指标见 [models/rans_head/experiment_records.md](models/rans_head/experiment_records.md) 与 [verification/neural/README.md](verification/neural/README.md)。
- **DPanel 代理采点**：`freeass_balanced_sobol_v1` 已冻结 120 架 / 720 工况计划。12 族抽算初次 `48/72` 前向、`7/12` 梯度；修复 T 尾浮点索引后该工况复跑 `6/6`、`1/1`。见 [models/panel_surrogate/experiment_records.md](models/panel_surrogate/experiment_records.md)。
- **`S-A RANS/` 多翼管线**：`manifest_100_cases.json`（25 架 × 4 角）仍为计划；不计入公开五折 `public_cv5`。带桨同机对照须独立关桨基线、同盘区网格与 `v5` 滑流输入（`panel_mach=0`）。

## 当前阻塞与未解决问题

1. **复杂轮廓壁面准入**：`seed=20261223`（目标 `3,500`）下，鸭翼 `.58` 通过（`3,684`）/ 本机自交；T 尾本机通过（`3,721`）/ `.58` 自交；双尾撑两端均因自交或体积失真（约 `4.6%`，试验最好 `−3.19%`）拒收。关根部桥接虽清零 T 尾 78 对根部碰撞，但显著改变载荷（`CL 0.775→0.677`、`CDi 0.0160→0.0332`）；鸭翼仍剩 `170` 对桥外碰壁。
2. **Track 2 多翼碰壁与推进**：双尾撑 20° 主动避障推移近 1 弦长，减弱推移会使双尾撑 4° 再次碰壁；`3–6` 组强干扰与近距斜撑构型收敛率仍偏低。
3. **Track 1 异常壁面压力与代理抽算**：`150` 号中部尖峰与双三角翼后部翼尖尖峰未消解；代理抽算中双尾撑建网、部分家族非法压力与少数梯度仍待查。
4. **COCOANet 预览耗时与缺权重**：无缓存剖析约 `45 s`（Gmsh 分区 ~14 s、生成 ~8 s、壁面投影 ~4 s）；`.58` 缺少兼容 `v5` 的 RANS 修正头权重。
5. **本地 `S-A RANS/` 遗留**：`A04 2°` 开桨与 `D01 0°/5.5°` 最终窗口失败待复查（`D01` 尾迹接触单列）。
6. **后续待启**：`public_cv5` 整折制标（待确认）、`P2-2` 10k+ 规模扩展（暂缓）、`P2-3` 可微设计优化闭环、`CD_pressure` AMR 指示量跨密度一致性、后置/串列作动盘外部对照与 GitHub 推送（待代理恢复）。

## 下一步优先级

1. 验证统一轮廓网格分区边界能否沿连续可信折线走，救回鸭翼 / T 尾 / 双尾撑壁面准入并压缩 COCOANet 曲面参数化开销。
2. 分别排查根部桥接与近场绕流、Track 1 薄缝/翼尖异常压力，以及 `A04`/`D01` 最终窗口失败；补齐后置/串列作动盘外部参照。
3. 用户确认后启动 `public_cv5` 固定尾迹 `v5` 整折制标与独立 P3 `v5` 修正头 / 快代理五折训练（并刷新 `.58` 兼容权重）。
4. Track 2 继续按四项工程指标定位影响载荷/力矩的近场释放与多翼推进瓶颈（见 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md)）。

## 文档入口

| 文档 | 内容 |
|---|---|
| [docs/README.md](docs/README.md) | **Track 1 / Track 2 与独立 P3 模块唯一定义表**及文档索引 |
| [AGENTS.md](AGENTS.md) / [GEMINI.md](GEMINI.md) | 协作环境规范、工程约束 / Gemini 专用校准与[研发判断与自我审查原则](GEMINI.md#研发判断与自我审查原则) |
| [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) / [docs/ROADMAP_P3_NEURAL.md](docs/ROADMAP_P3_NEURAL.md) | Track 2 与白盒收口清单 / 独立 P3 神经模块路线图 |
| [docs/MODEL.md](docs/MODEL.md) · [NUMERICS.md](docs/NUMERICS.md) · [INTERFACE.md](docs/INTERFACE.md) · [VALIDATION.md](docs/VALIDATION.md) | 数学模型、数值实现、接口契约与验证手册 |
| [models/README.md](models/README.md) · [tools/web/README.md](tools/web/README.md) · [S-A RANS/README.md](S-A%20RANS/README.md) | 模型产物库、Web 工作台与本地多翼 CFD 管线 |
