# 项目状态

**带盘制标**：直接带盘求解、分片写回、冻结工作点形状梯度和混批已用合成半翼开关对照验证。旧贴盘分片拒收；真实 RANS 马赫数与配对面元不可压假设分别记录。未验证真实带盘 RANS 泛化或快代理无求解器推理。

**作动盘**：固定尾迹后置盘跨片假速度和倾斜进距比已修。改为滑流面平均后，半模直翼 8 种位置 × 4 档展向网格 × 无盘/单向/双向 96/96 通过。前置盘机体升力增量由 −0.028～+0.068 收窄到 +0.045～+0.051；单后盘轴向入流 0.976，串列后盘 1.345，前盘 0.962→0.965。翼尖增量小且对网格敏感；后置和串列无外部验证。见[作动盘接口](docs/INTERFACE.md)。

更新：2026-12-28（分支：`master`，唯一状态入口；历史演变见 `git log`）。

**训练主线**：代理制标与修正头训练统一使用固定尾迹，拒收自由尾迹分片和来源不明的配对权重。自由尾迹独立研发。求解器按[工程验证](docs/VALIDATION.md)评估；快代理按 [P3 Phase 3](docs/ROADMAP_P3_NEURAL.md) 核对切换增量、梯度方向和端到端吞吐。

**多翼 RANS**：本机少量结果只保留历史资料，不进入两模型共享五折、评价或统计。独立 freeAss 几何采样不受影响。

**项目清理与单一版本收拢（2026-12-27）**：已完成全盘清理与 `GRASS-plane` 式 Git 远端管理（`sync_code_to_server.ps1` → bare `/mnt/sda/zyx/dpanel.git` → 唯一工作树 `/mnt/sda/zyx/Dpanel`，废弃 `~/dpanel_worker` 与 `runs/web/dataset_preview/src`）。已清理本机与 `.58` 全部旧缓存/旧分片/旧权重（`.58` 释放 ~29 GB 含 `BlendedNet_Released.zip`，保留全部原始 CFD 数据、`data/cocoanet/cocoanet_full.jsonl` 与 `data/unified_rans_v1/quarantine_manifest.json`；本机释放 3.2 GB 含中间 `.sim` 快照）。神经网络特征契约锁定唯一 **`feature_version = "v5"`（`16, 13, 3`）**，退役 11 个旧阶段脚本，网格配置锁定 `rans_smoothing_v21` / `gmsh5_exposed_skin_v21`。

**统一表面网格**：由纯几何建立连续尺寸场，采用最大主曲率对应的圆弧弦高和对壁距离分配密度，边上尺寸斜率限为 0.2；单次 Gmsh 铺网，实际半模壁面超过 4,000 面即拒收。相对接近面数的前一对照，薄翼前缘边长中位数缩短约 15%，前缘法向误差 p95 从 25.9° 降至 21.8°。三例 BlendedNet 约 3,000 面均通过固定解；加到 3,716–3,748 面时，三例前缘法向误差和截线位置误差均下降，每例仍只有一组尾迹且避碰前没有碰壁。前缘加密并不处处成立，3,000 面档有两例的前带边长仍大于中弦；两档间升力系数最多变化约 1.7%，诱导阻力系数最多变化约 4.2%，尚不能算网格收敛或追平退役二维路径。见[验证手册](docs/VALIDATION.md#21-统一表面网格与-track-1)。

**BlendedNet 尾迹与 Track 1**：新网格三例在避碰前由 4/4/3 组变为各一组，碰壁面片对由 74/0/10 归零，不触发推移；固定求解 2/3→3/3。`v5` 有 100/103/75 条带及有限的带符号势跳，和原网格的特征分布有差异，未声明换网对既有模型无回归。固定后缘、保持同一壁面与同一尾迹几何，只压缩直尾迹流向分段后，三例全部通过，载荷差低于 5e−15、`v5` 物理通道最大差 1.2e−10；同批固定求解时间 3.09–3.71 秒降至 1.72–2.35 秒。解析直条带与同长度面片的壁面势及速度相对差约 1e−15；直接改为半无限引入约 0.12%–0.20% 的尾迹势变化和约 0.011%–0.013% 的诱导速度变化。固定算子仍需接入和伴随验证；仅交换后缘的空间分布和壁面量，无需更改特征契约或重训。

**真实端壁接触**：加密 CAD 后鸭翼样本的壁面拓扑合法，首次尾迹仍有 348 个碰壁面片对，现有修正推移最大 2.08 个几何弦。后续保持近场拓扑和墙面反馈，验证远场无面片输运；隐式直条带的 BWB 成功不作为自由尾迹或鸭翼碰壁的验收证据。

**Web 数据集换网**：七库、全部随机和 freeAss 均接入轮廓网格。七库各一例的预览与固定求解逐面一致，均有有限的 13 个 `v5` 物理通道与后缘势跳；另测三例 BlendedNet，四例均为一组尾迹。原始参考场投到新面，.58 缺少兼容 RANS 修正头权重，未验证推理误差。实时求解跳过仅供预览的尾迹构建。COCOANet 慢例无缓存剖析约 45 秒，其中 Gmsh 分区约 14 秒、生成约 8 秒，壁面投影约 4 秒，优先减少重复的曲面参数化成本。复现见[验证手册](docs/VALIDATION.md#21-统一表面网格与-track-1)。

**复杂壁面准入**：高精度输入、同一 freeAss 种子 20261223 下，目标 3,500 的鸭翼在 .58 以 3,684 面通过、本机自交；T 尾在本机以 3,721 面通过、在 .58 自交，双尾撑仍拒收。Gmsh 全局 60° 特征角在 .58 救回鸭翼和 T 尾，双尾撑在 3,744–3,919 面仍丢失约 4.6% 体积；三例 BlendedNet 从各一条尾迹变为 3/2/2 条，1 例固定解失败。把弦高容差进一步与壁面净距联动，也未救回本机两颗双尾撑种子。生产默认与 4,000 面、3% 体积门禁维持；下一步验证分区边界是否能沿可信的连续折线走，避免强行切遍全表面。

**曲面分区反例**：两端实际均用 Gmsh 5.0.0。单纯调整分区方向使本机鸭翼通过，但双尾撑两个种子仍自交或体积失真。离散 CAD 原生折线试验最好将双尾撑体积差压到 −3.19%，仍未准入；按法向分成更多小曲面则使两个双尾撑种子均超过实际面数上限。对未准入网格逐段积分，误差集中在前部圆钝区及尾撑横截面的一侧。保留这些区域的长曲线和限制跨缝边，优先于继续增加全局分区数。

**同壁面桥接对照**：本机 T 尾初始 78 对碰壁均在根部桥接条带，最早在第 0 排；现有避让将尾迹推移最多 1.40 个求解弦长。关闭桥接后碰壁清零，6° 固定解均完成，但 $C_L$ 从 0.775 变到 0.677、$C_{Di}$ 从 0.0160 变到 0.0332。.58 鸭翼同壁面关桥接后仍有 170 对碰壁（原 404），两种设置的首个已记录桥外交点均距释放点约 0.14 个求解弦长。应分别验证根部连通与近场绕流，不能用关闭桥接冒充物理解。复现和截断说明见[验证手册](docs/VALIDATION.md#21-统一表面网格与-track-1)。

**近场与远场分离**：本机 T 尾和独立双翼、.58 鸭翼与三例 BlendedNet，保留已接受的近场和带符号势跳，仅替换湿壁下游 24 个求解弦长的延伸段；各取 384 个壁面点，解析与显式总尾迹势相对差不超过 1.1e−13、诱导速度不超过 3.6e−15。验证的是同支撑、同势跳的场，尚未重解载荷或验证动态输运；保留生产算子。三例 BlendedNet 实测 3,716–3,748 面，均获单组尾迹、初始零碰壁，固定解 3/3；.58 壁面重划、尾迹构建及固定求解阶段合计 7.7–9.1 秒，不含源数据读取和新增诊断。

**Web 新网格与 Track 1**：更新 8832 实时网格和检查样例。统一自动目标下限调到 2,050；七个数据集各一例全部通过预览，实际 2,010–2,241 面。COCOANet 原默认档的原生网格出现反向重合三角形；抵消后仍自交，采用新统一目标才通过。BlendedNet 实时预览抽查为 2,120 面，STEP 的 4,000 目标输出 3,580 面，4,001 请求由服务端拒绝。历史结果随原网格重放。固定尾迹在制标和 Web 实时 Track 1 中保留原始第一段和任何弯折段，只合并已通过接触检查且势跳沿程不变的有限直尾段。合并到后缘会改变冻结尾迹的形状梯度；保留首段后，半翼伴随对照通过。三例 BlendedNet 和独立双翼在同一壁面、6° 对照均通过，尾迹面数减至三分之一，最大 v5 偏差约 5e−10、载荷差低于 1e−13；本机两进程一次计时，两例 BWB 快约 27%、一例慢约 17%、双翼快约 46%。RANS 头推理、训练与数据重算暂缓。复杂多翼和真实近场绕流仍待独立验证。

**白盒自由尾迹**：五构型 −5°/4°/20° 复验仍为 11/15。新增主动避障候选偏移和已接受后备修正的记录。双尾撑 20° 的候选推移近一个求解弦长；局部流线可绕行，接回整片后仍碰壁，鸭翼两个根部释放对照同样未救回。减弱推移对 T 尾 20° 的载荷影响小，但使已经收敛的双尾撑 4° 再次碰壁，因此维持当前默认。后续优先检查哪一段既需要更自然的推进、又会影响载荷与力矩。见[对照与复现](verification/panel_physics/README.md#freewake-transport-comparison)。

**共享五折**：整折 `16,747` 例生产仍暂停，待用户确认后启动。`public_cv5` 冻结公开 5 库 16,747 个候选、2,175 个几何/轨迹标识。旧 `precompute` 504 条仅作诊断，禁止混入新库。

**固定尾迹不可压先验（Upgrade 2A）与批量试点（v17）**：Track 1 固定尾迹教师默认改用 `panel_mach = 0.0`（纯 3D 不可压椭圆势先验，单几何复用 1 次矩阵分解；真实来流 `mach` 完整透传至 $F_a$），`PanelSurrogateNet` 新增 `incompressible_prior=True` 模式。RTX PRO 6000 GPU 1 无缓存 `v17` 隔离试点（折 0 & 2，`267` 个真实 RANS 工况，未启 VJP）达成 **`267/267 (100.0%)` `fixed_completed`**（耗时 **`215.6 s`**，较此前 `161/267`、`362.1 s` 显著提升；`BlendedNet 148/148`、`COCOANet 40/40`、`Double-Delta 27/27`、`MF-VortexNet 39/39`、`OptiWing3D 13/13`），并核验分片零旧缓存复用。**跨网格扰动复验（Benchmark B，`v17`, `M=0.0`）**：7 架代表机 × 3 档 × 2 改形 **`42/42`** 有限通过；`704`/`790`/`1571`/`2265` 达成 **`12/12`** 连续全展向桥接且 `ΔCL > 0`、`ΔCM_y < 0`；全部 21 对为 `ΔCL > 0: 17/21`、`ΔCM_y < 0: 18/21`（剩余边界：`150` 细档、`158` 0.9 档回退与封闭涵道离群例 `1556` 在独立重划网间仍存在桥接切换）。见[实测记录](models/rans_head/experiment_records.md)。

**后缘信息传递**：同解锐边提示相对无提示的最大误差变化仅 0.0021，暂不改默认。150 号中部压力尖峰停用尾迹仍存在；加强壁面约束缓解尖峰但未使压力合法，并明显改变力矩。双三角翼尖峰在后部翼尖，去掉尾迹则同时丢掉升力；局部加密和切换现有后缘条件不能在保留载荷时恢复合法压力。下一步分别核对薄缝壁面离散和翼尖尾迹附着/流向。

**DPanel 代理采样**：[确定性策略](docs/ROADMAP_P3_NEURAL.md#dpanel-代理采点固定策略-freeass_balanced_sobol_v1)已冻结两批真实 freeAss 几何（120 架 / 720 工况计划），一次排完和分批追加完全一致。单卡抽算 12 个几何族各一架，初次 48/72 前向、7/12 计划梯度；修复 T 尾沿一条壁面边过中线时索引被变成浮点数，原工况复跑 6/6 前向、1/1 梯度。双尾撑建网、部分家族非法压力、少数梯度仍未解决。见[代理记录](models/panel_surrogate/experiment_records.md)。

**训练诊断**：测点调权按有效工况计数，可低频记录压力、摩阻、升力、阻力与力矩对共享层的带权梯度。共享入口拒收含本机多翼的旧清单与分片。

Web 工作台支持逗号分隔迎角与 1–8 档网格密度批量收敛计算（同时展示网格挡位名、网格大小 `chord×span`/$\bar{h}$ 与壁面/尾迹面数）、升序批算、逐角/逐档 Cp 与尾迹回放、收敛与对照曲线、固定尾迹亚声速马赫数（$M \in [0, 0.7]$）、Trefftz `CDi` 阻力口径提示、**推进器作动盘配置与实时 3D 滑流预览**（默认双向耦合、支持 RPM+$V_\infty$/前进比 $J$/直推 $T_c$、螺旋桨有旋流与涵道/喷气无旋流双模式、全展与半模统一默认异向对称对转、纯机体载荷 + 推进器 `propulsion` 分项独立输出），并将设计库 6 构型与 Euler/VSPAERO/P1-4/AMR/P2-Prop 文献对照共 28 项归档基准整合为统一**只读对照**入口（含 Chao & van Dam 圆形翼尖端盖 2×2 固定/自由 × $M=0/0.25$ 基准；全量含壁面 $C_p$、支持「基于此几何新建计算」克隆解锁并保留推进器配置），同时支持本机（CPU / CUDA）与远程 SSH GPU 节点（如 `ps@192.168.3.58` 双 RTX PRO 6000，实时探测空闲显存与负载、自动选最闲卡、自动按哈希同步代码、全 GPU 求解且仅占 2 线程）的在线设备切换与刷新（配置见 `tools/web/compute_targets.json`）。普通固定尾迹批算复用分解，自由尾迹批算复用壁面静态算子；两条自由尾迹默认开放延拓，并在 CRM/串列翼上统一支持 `initial_alpha=0` 与机身桥接释放。固定与自由尾迹均可逐角加密，Cp 图用洋红网格线标出实际细分的壁面和尾迹，视角只按壁面计算。AMR 限对称自动挤出尾迹与 pressure 闭合，敏感性云图仅支持未启用 AMR 的单角求解。默认本机求解线程提升至物理核档（最高 16 线程），`weak_doublet_matrix` 前/反向目标分块将联翼 6428 面 CUDA AMR 峰值显存从 OOM（>5.8 GB）压至 1.30 GB；求解与反传链路均面向 RTX PRO 6000 完成 GPU-First 加速：前向 4 个融合 FP64 Triton CUDA 核（[p1_triton_kernels.py](panel/p1_triton_kernels.py)）、GPU 静态缓存/稀疏面梯度、快速 QR 初值与 GPU 批量壁面接触查询（commit `70d5b6c`）；反传新增融合 FP64 Triton 弱双层反向核 `triton_weak_doublet_bwd`（原生支持壁面自面奇异与尾迹 `source_basis` 直接收缩，与 PyTorch FP64 相对误差 `3.7e-15..4.4e-14`）、全 GPU `solve_device="cuda"` 隐式伴随（`pressure` & `potential_jump`）、向量化 `area` 后缘恢复与稀疏面梯度，并透传至 `face_sensitivity` / `adjoint_amr` / `automatic_wake` / Web `solve_runner`。在远程 RTX PRO 6000（2 线程）上：前向（主机负载 ~315）CRM `check` 6664 面固定尾迹 7 角极曲线 `3.808 → 0.825 s`（**4.62×**）、单角 `3.117 → 0.623 s`（**5.00×**）、涡线 12 步 `12.730 → 3.967 s`（**3.21×**）、涡面 12 步 `11.327 → 2.983 s`（**3.80×**）；反传（主机负载 ~766）CRM `screen` 1392 面 `frozen_grad` `6.996 → 0.473 s`（**14.8×**）、`face_sens` `14.519 → 0.553 s`（**26.3×**），CRM `design` 3236 面 `frozen_grad` `44.977 → 0.844 s`（**53.3×**，单次反传 `0.330 s`）、`face_sens` `82.655 → 1.096 s`（**75.4×**，6 排尾迹 `89.905 → 1.396 s` / **64.4×**），CRM `check` 6664 面全流程进入 `2.85 s`（单次反传 `1.08 s`、`face_sens` `4.63 s`）。

## 当前主线能力

> **历史白盒自由尾迹复验（不作为 P3 训练基线）。** [稳定性与 DRY 协同复验（`20261223_stability_codesign`）](verification/neural/README.md#stability-codesign)已完成（commits `1da3de9`、`68dc5cb`、`65da733`、`95bdf78`）：全链路正 $y$ 半模规则已写入 `AGENTS.md`；翼型/机身管状体纯几何分类修复至 **398/398**（`med_turn > 75°`）、拓扑传播 `face_component_id`、消除 `y=0` 根部月牙狭长片与垂尾根交线短残桩（`canard_layout` `4` 组、`box_joined_wing` `3` 组、`t_tail_layout` `3` 组）；批量 3-RHS 半目标 VJP 将 RTX 5060 `1,508` 半面梯度耗时从 `21.71 s` 降至 `13.38 s`、PRO 6000 压至中位 `0.50 s/例`（较 `v10` `0.93 s` 均值降 `45%`）；`three_surface_layout`（`seed=1301094575`）半面数从 `3,755` 降至 `2,154` 并消除 `180 s` 超时（`6°: 63.71 s`, `12°: 57.18 s`）。**`.58` RTX PRO 6000 GPU 0 全分母复验**（同 `v10` 10 构型 × 4 角，`M=0.2`）：`target=500` **L1 & VJP 从 `27/40` 提升至 `30/40`**（常规 **16/16**、BWB **8/12**、多翼 **3/12 → 6/12**，其中 `t_tail_layout` **`0/4 → 4/4`**、`box_joined_wing` **`1/4 → 2/4`**、`canard_layout` **`0/4`**），总耗时 **`637.83 s → 399.19 s`**（**`23.62 s → 13.31 s/有效样本`**，含建网、失败与 VJP，降 **43.6%**）；`target=800` 为 **`26/40`**（`701.20 s`，`26.97 s/有效样本`）。OpenVSP 3.57.1 / VSPAERO 多翼外部对照：`detached_tandem` `4/4` 自由尾迹与厚面元 `wi5` 趋势一致，`box_joined_wing`/`t_tail_layout` 各 `3/4`（本地 `800` 档），`canard_layout` 固定尾迹吻合 VLM 而自由尾迹仍 `0/4`（前翼尾迹直击主翼）；`geom_949` 仍 `0/4`。`7/7` 物理审计全过，仍高于 24 h 单卡软参考，**暂未启动全量 14k/25k 制标或训练**。
> **[半模效率复核](verification/neural/README.md)**：本机 RTX 5060、`1,508` 半面（`target=1050`），`fixed_warm 936.4 ms`、`free_cached 1464.4 ms`、批量 3-RHS 三载荷白盒伴随 **`13.38 s`**（无 Triton；此前逐 RHS 为 `21.71 s`）；Fast 前向单例 `20.69 ms`，B64 摊销 `0.89 ms`。

**[面元法正确性审计与修复验收指南](verification/panel_physics/README.md)** 7 组 CPU 对照中的全部 8 项问题（#1–#8）已闭环解决：
- `#1` 旋流镜像相容性（`107248b`）：`symmetry=True` 严格拒绝同向双桨有旋、中线有旋/侧偏及非对称推力；默认 `symmetry=None` 自动回退全模求解（`max_cp_delta < 1e-12`），对转双桨与中线无旋涵道正常走半域；
- `#4` 压力 Kutta 几何尺度不变性（`1cc8966`）：前向与隐式伴随统一按 $L_{\mathrm{ref}} = c_{\mathrm{ref}}$ 无量纲化，`scale=1` 与 `scale=1000` 载荷对齐至 15 位有效数字（`kutta_rms=5.19e-11`，`resolved`）；
- `#3` 自由尾迹接触审计状态机（`b67c715`）：区分 `unchecked` / `passed` / `failed`，进入停机或返回收敛前强制执行末态 `geometry_audit`，涡线与面片穿壁末态均正确拦截（`contacts=False`、`converged=False`）；
- `#5` 可压缩自由尾迹物理空间 L1（`580a826`）：每轮经幂等 `apply_gothert_loads` 恢复物理载荷后再记 `history`/回调与判滑窗，`history[-1]` 与 `state` 严格一致；
- `#6` 冻结尾迹敏感性算子对齐（`1cf22c3`）：自由尾迹末态网格标记 `wake_operator_mode`，`face_sensitivity` 自动重建 `24c` 延拓与涡线双剖分，基准载荷对齐至 `5e-15`（`web_load_match=True`）；
- `#7` 无尾迹闭合体作动盘可微分支（`1bc9079`）：`fixed_candidate_loads` 闭合体路径补齐盘源势右端、切向速度与 $\Delta C_{p0}$，前向对齐 `1e-15` 且中心差分通过；
- `#2` 通用多翼 2D Trefftz 互诱导阻力（`a4f2537`）：新增 `exact_trefftz_multi_sheet`，统一覆盖单翼、平行双翼（与 `ideal_parallel_drag` 相对差 `4.88e-15`）、共面串列、盒式翼、CRM 与非单调双垂尾；
- `#8` 作动盘滑流升级为 **Conway (1995) 精确闭式解析解**：[actuator_disk.py](panel/actuator_disk.py) 在扁椭球坐标中以半整数幂精确谐势构造轴/径向速度（无轮毂 `conway_elliptic` 走单半径精确闭式 $g_2-g_3$，含轮毂与 `uniform` 走 $C^1$ 精确闭式 $g_2$ 有限叠加，零椭圆积分、无奇异、全程纯 Torch FP64 可微），物理审计 5 点无量纲散度由 `[-0.052..+0.026]` 降至机器零 **`[2.4e-16..−4.3e-15]`**，滑流外旋度 `< 4e-15`；TU Delft PROWIM 风洞重跑验证尾流耙峰值偏差由 `-9.6% → -1.5%`，常规构型自由尾迹双向 $\Delta C_{L,\mathrm{sys}}$ MAE 降至 **`0.0058`**（72/72 全收敛）。
- 复核：`tools.panel_physics_audit --case all` 7/7 达标，关联回归与非宏观测试全绿。

Web 矩阵装配默认优先 CUDA，壁面 Cp 色标按当前迎角独立计算。

面片自由尾迹局部限步失败时全局减半重试，耗尽则返回最后有效状态并标记几何受阻。Web 扫角按角隔离异常，失败原因随 CSV 导出。BWB 远场与收敛复核见 P1-5。

- **固定尾迹主线（基本成熟）**：PyTorch P1 Galerkin 弱壁面 + `pressure` Kutta（默认，白化坐标缩放薄 SVD / R-SVD 无平方 Woodbury 步，修复密网格下显式 $S = I + Y^T Y$ 奇异崩溃与非有限/非下降步 `status=2/3` 误报 `success=True`）+ `area` 同节点后缘恢复，支持无标签闭合外壁自动尖脊识别、镜像对称装配、连续翼根势跃传递、六构型参数化放样库（`screen`/`design`/`check`）、`make_wing` 两排中弧线对称条带翼尖封盖与可选旋转圆形翼尖端盖（`tip_cap="round"` + `taper`）及 Duffy 极点保对称对角线切分（对称翼 $\alpha=0^\circ$ 升力达机器精度 `~8e-15`，`nc=30` 翼尖最差三角形质量提升 80×）、精确 Trefftz 诱导阻力 `CDi`、固定拓扑外壁隐式伴随（逐源块 checkpoint 降显存）及本地浏览器工作台（`tools/web`：含多刻度网格收敛图、数据点实测值、求解耗时透传与去除单迎角冗余极曲线视图）。
- **自由尾迹主线（有限核涡带与正则化材料面片）**：
  - `solve_filament_free_wake` 已新增 3D Gothert 亚音速压缩性修正（`mach`），在 Chao & van Dam 梯形翼圆形翼尖端盖 `12×40` 网格（$M=0.25, \alpha=4^\circ$）上，固定与涡线自由尾迹 `CL` 相对 Euler 文献均收窄至 **`-0.35% / -0.26%`**、Trefftz `CDi` 偏差 **`+0.10% / +0.14%`**（[round_cap_comparison.json](verification/euler_tapered_wing/round_cap_comparison.json)）。
  - 全仓活跃代码、测试、Web 与文档已彻底移除一刀切的 `physical_accuracy_accepted=False` 字段。
  - [p1_steady_free_wake.py](panel/p1_steady_free_wake.py) 与 [p1_filament_free_wake.py](panel/p1_filament_free_wake.py) 已完成 **L1 工程收敛**（`engineering_converged` / `converged`，含 `stop_at_engineering=True`）与 **L2 物理平衡诊断**（`balance_diagnostics` / `physical_equilibrium`）解耦，并修复 `contacts` 因早期瞬态接触永久污染后续收敛步的缺陷。
  - [Web 求解与界面](tools/web/solve_runner.py) 已启用 `stop_at_engineering=True`，分栏展示工程收敛状态与物理平衡诊断，并正常渲染 3D Cp/尾迹结果及面元法向敏感性云图。
- **文档与仓库清理（2026-12-16 全仓瘦身与 DRY 重构）**：
  - 移除顶层冻结研究包（`lifting3d/`、`airfoil2d/`、`volume/`、`potential/`、`core/`、`torch_panel/`）、根目录失效脚本（`aero.py`、`rerun_audit.py`）与本地未追踪冗余目录（`audit/`、`.conda_env/`、`upgrade/`）；
  - 移除 Web `solve_runner.py` 死 `p0` 分支，清理 `panel/` 与 `test/` 中 42 个零引用旧 P0/验证脚本，将 `cad_half.py` 依赖的 3 个纯几何辅助模块（`cad_components`/`cad_contact`/`cad_te`）独立迁入 `panel/`；
  - 将主线唯一用到的几何门禁（`GeometryGates`/`geometry_audit`/`clip_step_update`/`wake_wall_attachments`）从 `p1_coupled_material_wake.py` 迁入 `panel/p1_geometry_contact.py`，并将 `tools/issue84/`、`tools/issue92/` 退役（保留的 VSPAERO/Trefftz 基准辅助迁至功能目录 `tools/vspaero_bench/`，单测夹具迁至 `test/fixtures_s1_problem.py` / `test/fixtures_s2_loads.py`）；
  - 主线 DRY 收拢：新增 `panel/p1_free_wake_common.py` 统一 `p1_steady_free_wake` 与 `p1_filament_free_wake` 的 `Anderson`、L1/L2 收敛与诊断、静态算子复用及双向作动盘外循环；收拢 `p1_cst_gradient.py` 中 `_FixedWakeImplicit` 与 `_PotentialJumpImplicit` 的白化装配/线性初值/梯度解包；统一 `pressure_kutta_acceptance`、`torch_available` 与 Web `plain()`；`pytest.ini` 增设 `testpaths = test`。
  - **测试梳理与无引用遗留模块清理（方案 C）**：移除 15 个遗留/冻结范围测试文件与 13 个零引用遗留 `panel/`/`tools/` 模块（含 `p1_coupled_material_wake.py`、`base_pressure.py`、`gamma_refinement.py`、`torch_bridge.py` 等）；将 8 处重复的 Torch AST 边界检查收拢至 `test/test_torch_boundary_contract.py`，精简 `test_p1_lifting_g2_pressure_floor.py`/`test_backend_dispatch.py` 中过度防御与退场后端墓碑断言；补齐 `test/test_p1_free_wake_common.py`、`test/test_p1_triton_kernels.py` 与 `test/test_half_surface_mesh.py` 三项核心单测。
  - 重构后验收：全量非宏观测试 **634/634** 通过（7 跳过、23 宏观排除，零失败）；全部 8 组对比算例（`calibration`、`euler_span_efficiency`、`euler_tapered_wing`、`polar_reuse`、`fixed_wake_envelope`、`prop_wing_benchmark`、`prowim_validation`、`concept_sweep --case engineering`）**8/8** 全通过。

## 层面 A 验收

按 [路线图](docs/ROADMAP_P1.md) 的工程收敛标准记录。

1. **[x] P1-1**：原第 5 步末次回溯 8°、16° 终点真交，12°、20° 异步误报。同步二分 + 碰撞节点缩步后 8/12/16/20° 仍全部终点真交（451/448、324/321、387/384、324/320），CUDA 分别 21.23（冷）/4.20/5.95/5.34 s，原始映射 0.70–4.24c。19 项通过；对照见 [原基线](verification/concept_sweep/wake_step.json)。
2. **[x] P1-2**：`python -m tools.wake_step_study --case arc --out verification/concept_sweep/arclength.json`：224 面 stream CUDA 8/8 零接触，27.59 s 含冷启动；20° 14→8 步、3.72→2.73 s，ΔCL 4.04e−6。五步漂移 CL/CD ≤5.67e−6/1.99e−6。20° 6→10 格 ΔCL/CD +.09316/+.03137，翻对角 −21.22 counts；stream 后翼 CL/整机 CM_y 相对来流固定初值 −.01395/+.01500。35 项通过。
3. **[x] P1-3**：`python -m tools.wake_core_study --case all --out verification/concept_sweep/core.json`：CUDA taper10 1020 面 8/8，30.77 s，20° 7.83 s；dense 20° 9 步，五步 CL/CD 漂移 2.11e−7/1.70e−7，6→10 格 ΔCL/CD +.09267/+.03126，双剖分平均翻面差 <1e−8 counts。相对来流固定基准后翼 CL −.01328，CM_y +.01197。20° 三核弥散均过、常核均未过；47 通过 1 跳过。
4. **[x] P1-4**：CUDA 六模型 46/48（95.83%），宏观通过；串列翼 16°、20° 均为 ridge_1:0 与 ridge_0:48 终点真交。CRM 约束过渡 screen/design 8/8、64.38/159.02 s，20° 加密 ΔCL +.04376，后翼相对固定 ΔCL −.00037/−.00011，ΔCM_y −.0336/−.0382。串列翼 12° 后翼 −.0564，ΔCM_y +.10885。两组 VSPAERO 对照与复现见 docs/VALIDATION.md。
5. **[x] P2-Polar**：CUDA 装配 taper10 1020 面 15 点，逐点 3.0495 s → 复用 0.3007 s（10.14×）；预分解 185.55 ms，平均每角 7.68 ms，14 次热启动。CL/CDp/CM_y 最大绝对差 2.93e−14/4.63e−15/3.09e−14。三闭合、对称开关与自动活性切换均有测试；全量非宏观 724 通过、8 跳过、23 宏观排除，443.84 s。

### 本阶段冻结范围

未经明确指令，暂停投入工时于：黏性边界层/失速修正与黑盒 ML 代理、二维钝后缘变分环量（Taha / `base_pressure`）、全势流 P2（`potential/`/`volume/`）、高容差（`1e-9`）自由尾迹全耦合隐式伴随。

## 验证与边界

- 数据：[工程基准](verification/concept_sweep/engineering.json)、[外部对照](verification/concept_sweep/free_vsp.json)、[极曲线](verification/concept_sweep/polar_reuse.json)、[固定尾迹精度包络](verification/concept_sweep/fixed_wake_envelope.json)、[桨翼 VSPAERO 对照](verification/concept_sweep/prop_wing.json)、[TU Delft PROWIM 风洞验证](verification/concept_sweep/prowim_validation.json)、[Euler 展向效率](verification/euler_span_efficiency/results.json)、[Euler 梯形翼](verification/euler_tapered_wing/results.json)。单一环境与约束见 AGENTS.md。
- 全量宏观复核（2026-12-14 本机全量拉通，清理 11 月/P1-5 前旧宏观产物并重跑）：
  - **23/23 项 `-m macro` 全通过**（修复 `tools/concept_sweep.py::sizing()` 抽离 `tapered_wing` 后遗漏 `sections` 导致的 `NameError`）。
  - **自由尾迹宏观覆盖率大幅跃升**：`high_angle` 5 路线 `10/40 → 40/40 (100%)`、`adaptive` `27/82 → 82/82 (100%)`、`biplanes` `6/16 → 16/16 (100%)`、`nodal` `4/16 → 16/16 (100%)`；固定尾迹多构型极曲线（`roots`/`configurations`/`designs`/`junctions`/`sizing`）`1486/1486 (100%)`。
  - **六构型 −5°~20° 工程基准（`engineering`）**：接入涡线第一层（异组有限核穿越门禁解耦 + 异组交互核半径 1.5× 平滑）与第二层（网格自适应近壁切向滑移排斥 + 保弧长沿段/展向面心防穿透投影 + 撞壁面片局部外法向滑移）后，L1 从 **46/48 (95.83%) 提升至 48/48 (100%)**（本机 CUDA 总耗时 `110.31 s`）。`tandem` 全部 8/8 零回溯（`bf=1.00`）收敛：16° 12 步（`CL=1.535 vs VSP 1.630`, 后翼 `0.516 vs 0.532` 仅差 `-3.0%`, 续算 5 步漂移 `ΔCL=3.83e-7`）、20° 19 步（`CL=1.847 vs VSP 2.033`, 后翼 `0.602 vs 0.651`, 续算 5 步漂移 `ΔCL=1.25e-5`）；`tandem 12°` `CL` 误差 `-5.67%`（`1.1833 vs 1.2545`），`swept30 4°..20°` `CL` 误差 `-1.72%~-4.67%`。
  - **文献 Euler 与解析标模零回归**：Schirra & Watmuff `8×32` 四构型固定尾迹 `e` 偏差 `-0.09%~-0.35%`（与旧基线差 `≤3.3e-13`），`ellipse-double` 4 步自由尾迹 `filament` `raw_map_residual` 从 `0.9289 → 0.00844`（降 110×）、`sheet` 耗时 `8.90 s → 5.00 s`；Chao & van Dam `12×40` 梯形翼 `CL -3.30%`、`CDp -0.43%`、`CDi vs wake_CDi -0.23%`；`tools.calibration`（`C02/C04/C05`）全过。
- 本轮验收（按 [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) 顺次推进）：
  1. **[x] P1-5**：半无限射线、24c 壁面延拓、面积 RMS 和局部严重限幅比例；Web 首选涡线。BWB 6028 面 CUDA 8/12/16° 涡线 5/6/8 步、面片 5/9/7 步，均 3/3，零自交。末段 +8.08/+8.12°，相邻差 0.34/0.33°，五步最大 ΔCL 7.89e−6/9.86e−6、ΔCDp ≤2.15e−6；含续算及并发 349.1/310.7 s。涡线/面片 16° 从 4c 延至 12c ΔCL +6.53e−5/+7.01e−5。
     −5°~20° 四构型 CUDA 30/32，149.7 s，串列翼 16/20° 仍真交；12° 后翼固定/自由/VSPAERO CL .437/.405/.427，CM_y −.968/−.910/−1.016。双翼 20° 翻面差 <1e−8 counts，6→10 格 ΔCL +.0975，展向敏感性仍明显。非宏观首轮 727 通过 8 跳过，4 个失败修复后相关组 11/11，远场微测 5/5。
     复现：`python -m tools.wake_far_study --case all --surface runs/web/20261214-135359-78aee7/mesh/surface.json --out runs/far.json`；`--case controls --out verification/concept_sweep/far_controls.json`。分路线结果见 verification/concept_sweep/far_{filament,sheet}.json。
  2. **[x] P2-AMR**：对称自动挤出网格的固定/冻结自由尾迹伴随、共形二分、流向插排与热启动。壁面/尾迹方向导数相对差 9.85e−9/1.66e−7。全量非宏观 737 通过、8 跳过、23 宏观排除；诊断改用正则化速度后涡线与 AMR 20 项复测全过。
     `python -m tools.amr_study --case all --out verification/concept_sweep/amr.json`：CUDA 8° 同一中密度起点，35% 预算 taper10 固定/自由 1160 面，串列翼自由 936 面，CL 绝对误差 .00951/.00903/.00094，均低于 1244/1244/1008 面的均匀和纯恢复。CDp 误差 1.96/1.88/15.32 counts，纯恢复同预算 1.02/.75/14.09。串列翼较 1076 面纯恢复两指标均改善，前后翼选中近场第 0、1 段。伴随 1.57/5.11/6.07 s，纯恢复 .48/3.35/4.16 s。面数收益不代表加速或普遍阻力精度优势；粗起点多轮可能退化。
     下一步：检查 CDp 指示量跨密度一致性，再按路线图推进固定尾迹精度包络。
  3. **[x] P2-1（固定尾迹工程精度包络与亚声速压缩性）**：新增 3D Gothert / Prandtl–Glauert 亚声速压缩性变换（[panel/compressibility.py](panel/compressibility.py)，$M \in [0, 0.7]$，透传 `solve_multi` / `FixedWakePolarSolver` / `solve_active_wakes` / CLI `--mach` / Web / 远程 GPU）及固定尾迹阻力口径引导（Web/CLI 显式提示“诱导阻力看 Trefftz `CDi`，压力阻力需达到 `design`/`check` 档”）。
     复现：`python -m tools.fixed_wake_envelope --vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64 --device cuda --out verification/concept_sweep/fixed_wake_envelope.json`（CUDA 122.9 s）：
     - Euler Chao & van Dam（$M=0.25, 4^\circ, 12\times 40$）：接入 3D Gothert 后 $C_L$ 误差从 `−3.30% → −1.26%`，Trefftz $C_{D,i}$ 从 `−5.57% → −1.71%`，$C_{D,p}$ `+2.95%`；
     - Euler Schirra & Watmuff（$M=0.20, 4^\circ, 8\times 32$ 四构型）：$e$ 偏差 `−0.11%~−0.36%`，马赫不变性 $|\Delta e| \le 2.5\times 10^{-4}$；
     - OpenVSP 3.57.1 / VSPAERO 厚面元（$M\in\{0,0.3,0.5\}$）：矩/椭圆/30°后掠翼升力斜率差 `−3.1%..+5.8%`，马赫增益差 $\le 2.1\%$，矩/椭圆翼 $|\Delta C_{M,y}| \le 0.0028$，椭圆翼 DPanel $e=0.989$（准确贴合理论 1.0）；
     - 网格档位收敛（`taper10` / `crm` $4^\circ$）：`screen` 档 $C_{D,p}$ 误差达 `−13.2% / −52.8%`，而 Trefftz $C_{D,i}$ 仅 `−5.2% / −6.8%`；`design` 档 $C_{D,i}$ 收敛至 `−1.7% / −2.6%`。
     - 压缩性/设备/极曲线/Web 回归测试 `25/25` 全通过；详细误差表见 [docs/VALIDATION.md](docs/VALIDATION.md)。
  4. **[x] P2-Prop（可微作动盘推进器耦合：单/双向耦合、自由尾迹、隐式伴随、Web 3D 与风洞验证）**：
     - **核心物理与耦合（[panel/actuator_disk.py](panel/actuator_disk.py)，纯 PyTorch FP64）**：Conway (1995) 精确闭式扁椭球坐标解析滑流（无轮毂单半径 $g_2-g_3$ 与含轮毂/均匀 $C^1$ 闭式 $g_2$ 叠加，全域严格 $\nabla\cdot\mathbf{v}=0$、滑流外严格 $\nabla\times\mathbf{v}=0$）、盘面角动量守恒旋流 $v_\theta$、Bernoulli 滑流总压跃升 $\Delta C_{p0}$、精确单层源势弱右端项 $-S_{\mathrm{weak}}(\mathbf{v}_{\mathrm{disk}}\cdot\mathbf{n})$、默认异向对称对转镜像、纯机体载荷 `CL`/`CD_pressure`/`CM_y` + 独立 `propulsion` 分项；支持 **one-way**（类 VSPAERO）与 **two-way**（机翼/尾迹/其他盘诱导来流 + 可选 $C_T(J), C_P(J)$ 曲线/斜率反馈，复用预分解壁面矩阵 5–6 步收敛至 `<1e-5`）。
     - **自由尾迹与可微链**：同步接入 `solve_filament_free_wake` 与 `solve_steady_free_wake`（精确外部盘速度 $\mathbf{v}_{\mathrm{disk}} + \nabla S_S[\mathbf{v}_{\mathrm{disk}}\cdot\mathbf{n}]$ 驱动对流，外循环内同步更新双向入流）；接入 `_FixedWakeImplicit` / `_PotentialJumpImplicit` / `fixed_wake_geometry` / `face_sensitivity`（支持 CPU 与 `solve_device="cuda"` 对壁面 `xyz` 与盘位置/直径/轮毂/$C_T$/$C_P$ 全量隐式伴随，中心差分误差 `<1e-4`，并修复 `p1_potential_jump_torch._particular` 对称重复行零解缺陷）；接入 CLI `--disks`、远程 SSH GPU 透传与 Web 3D 实时作动盘/滑流预览。测试 `test/test_actuator_disk.py` + 关联回归全通过。
     - **VSPAERO 3.57.1 对照**（`python -m tools.prop_wing_benchmark --vsp-root D:/3D/Projects/OpenVSP-3.57.1-win64 --device cuda --out verification/concept_sweep/prop_wing.json`）：NACA 0012 AR=4 翼 $\alpha=4^\circ$ 干净翼固定/自由 DPanel vs VSPAERO 差 `0.7% / 0.07%`；内旋向上牵引桨 DPanel `0.3121` vs VSPAERO `0.3143`（`0.7%`）；双向耦合感知翼面阻塞与上洗使牵引桨/4桨 DEP `CL` 分别由 `0.3121→0.3144`、`0.3052→0.3080`。
     - **公开风洞验证（TU Delft `TUD-PROWIM-CAMB`, Sinnige et al. 2019, `DOI:10.4121/0b897fed-e6b2-4922-b2c1-58828be84da5`）**（`python -m tools.prowim_validation --device cuda --out verification/concept_sweep/prowim_validation.json`）：尾流耙峰值 $\Delta C_{p,t}$ 偏差 `-1.5%`（`1.037 vs 1.053`）；常规内翼布局 $J\in\{0.9,0.8,0.7\}, \alpha\in[-4^\circ,8^\circ]$ 固定尾迹推进升/阻力增量 MAE `0.0093 / 0.00262`、自由尾迹双向 MAE **`0.0058 / 0.00211`**（$J=0.7,4^\circ$ 双向 $\Delta C_{D,\mathrm{sys}}=-0.1596$ vs 实验 `-0.1596`）；翼尖布局固定尾迹 MAE `0.0101 / 0.00525`；准确复现翼尖内旋向上相对常规布局在 $J=0.7,8^\circ$ 下的减阻收益（实验 `-0.0159` vs DPanel `-0.0113`）；常规与翼尖自由尾迹全扫 **72/72 (100%)** `converged=True`。
- **Web 基准全量本地 RTX 5060 重跑、设备标签透传与自由尾迹主加载升级（2026-12-17）**：
  - 全量 Web 结果与前端耗时（顶部 `#resultTime`、结果表 `求解耗时`、收敛明细 `secNote`）统一标明硬件设备（如 `5.41 s · RTX 5060`、`1.85 s · RTX PRO 6000`、`120 ms · CPU`）；`compute_devices.device_metadata` / `solve_runner.py` / `pipeline.py` 自动写入 `device_name` 与 `device_label`。
  - 除纯 Trefftz / 非升力钝体 / 明确固定对照 / 非结构化 CAD 算例外，Web 基准主加载全面切换为自由尾迹（`design_{crm,bwb,joined_wing,box_wing,twin_tail}`、`amr_taper10`、`vspaero_{rect,swept30}`、`prop_prowim_{conv,tip}`，同时保留固定尾迹/VSPAERO 对比曲线）。
  - 全套 7 项基准在本机 `NVIDIA GeForce RTX 5060`（`torch 2.13.0+cu132`）顺序重跑验证通过：其中 PROWIM 常规与翼尖全扫 $J\in\{0.9,0.8,0.7\}\times\alpha\in[-4^\circ,8^\circ]$ 自由尾迹单/双向 **72/72 (100%)** 收敛（常规 2-way 增量 MAE $\Delta C_L=0.0081$、`design_*` 五构型 `check` 档 2000–6664 面全部 `converged=True`）；关联测试 `test/test_web_benchmarks_convergence.py` 等 **74/74** 全通过。
  - **Web 极曲线学术化升级、PROWIM 网格尺寸与混合 CUDA 加速及取消保留结果**：
    - 极曲线视图升级为多刻度学术规范图（`computeAcademicAxis` / 四周边框 / 虚线网格 / 零线 / 动态图例）并新增曲线显示筛选条 `#polarSeriesBar`（单选切换、全选/清空/反选、坐标轴实时重缩放），同时修复 VSPAERO 桨盘 3D 展示、`reference_area` / 迭代数透传及前端未定义字段保护；
    - 修复 [benchmarks.py](tools/web/benchmarks.py) 中 PROWIM（弦长 `0.24 m`、展长 `~1.50 m`）、`prop_vspaero_tractor` 与 `vspaero_{rect,swept30}` 的数值网格尺寸换算，统一按真实物理尺度映射到偶展向网格（PROWIM `size=0.1` 从 `30×100` / `12,232` 面修正为 `4×14` / `248` 面，本机自由尾迹 10 轮 `2.76 s` 收敛）；
    - 本机混合 CUDA 模式下（`assembly_device="cuda"` / `solve_device="cpu"`），[p1_solve_torch.py](panel/p1_solve_torch.py) 自动将作动盘单层源势弱右端项 `weak_source_rhs` 下放至 CUDA GPU 执行（FP64 精度一致至 `1e-10`），`12,232` 面 PROWIM 单步内层求解由 **`94.05 s → 7.8 s`（12.1×）**；
    - 支持 Web 取消求解后直接查看已完成结果：自由尾迹逐轮与扫角逐角原子写出 `partial_result.json`，多密度批算保留已完成档位，取消时自动落盘 `summary.json` 并在前端切换至结果视图（若尚未完成首步则自动保留同任务上一次已完成结果）。
- **P3 智能气动：Stage A（统一五折库 `f93d51f`）、Stage B（正交 `features_v3` 五折 `9498901`）与 Stage C（Kirchhoff 物理真空/吸力饱和 + 零泄露 `CalibratedRiskMonitor` 五折与 GPU 回退延迟审计）已全部完成。** 详见 [修正头实验记录](models/rans_head/experiment_records.md)、[代理实验记录](models/panel_surrogate/experiment_records.md)、[神经气动复审](verification/neural/README.md) 与 [ROADMAP_P3_NEURAL.md](docs/ROADMAP_P3_NEURAL.md)。
  - **Stage A 统一五折库（`unified_cv5_manifest.json`，`fp=e9cef768020084ea`, `split=00620dae7f7da386`）**：`k_nearest=8, normal_weight=0.08` 去锯齿重投影，核查 `14,036` 原始记录（剔除缺陷 `339`、隔离跨声速 `755`、单列洁净面元失败 `652`），形成 **`12,290` 洁净亚声速 L1 算例 / `2,165` 几何实体**（`blendednet 8,543`、`double_delta 2,335`、`optiwing3d 804`、`mf_vortexnet 608`；VJP `12,261`）+ 外部零样本 `PROWIM 86` 例。
  - **Stage C 正式基线（`route_c_v3_sat` + 配对 `route_d1_v3_sat`，5/5 折全部 `< 0.085` 无尖峰）**：
    - **`Route C v3-Sat` (Exact, `170.4k`)**：`CL=0.00563±0.00064 / CD=14.32±1.29 cts (P95 54.6) / CMy=0.00427 / Cp=0.0798±0.0013 (med 0.0657, P95 0.168) / Cf=0.00038 / taps=0.0795`；彻底根治 `double_delta` 尖峰（`fold_4: 0.1461→0.0801`，`dd_19240101XC α=19°` `RMSE 28.67→0.64`）；附着低马赫（`n=3,342`）`CL=0.0012 / CD=4.54 cts / Cp=0.0341`；零样本 `PROWIM` `CL=0.0457±0.0069`（较基线 `0.0732` 降 `37.6%`）；
    - **`Route D1-Swap v3-Sat` (Fast, `166.1k`)**：`CL=0.00668±0.00057 / CD=16.53±1.19 cts (P95 62.3) / Cp=0.0809±0.0019`；面板代理 `cp_main=0.0549±0.0025 / u_e=0.0273±0.0006 / CDp=5.82±0.25 cts`，冻结尾迹教师 VJP 余弦 `0.942/0.915/0.944`（非 RANS 梯度真值），切换偏差 `CD=6.54±0.40 cts / Cp=0.0379`；
    - **零泄露风险护栏与实测 GPU 回退代价**：5 折 `CalibratedRiskMonitor` `oob_r2_log_cd=0.380–0.451`；严格 4 折定阈值 `20%` 回退预算下，`Exact` `CD` 从 `14.32→8.87 cts`（`rec25=64.6%, rec50=74.1%`，vs `Mahalanobis 13.64 cts / 24.2%`），`Fast + |Fast-Exact|` 从 `16.53→9.98 cts`（`rec25=61.8%, rec50=75.8%`）。RTX PRO 6000 实测 `Fast b32=0.524 ms/例`，@20% 回退 `116.8 ms/例`（纯 Exact `581.1 ms/例`）。激波护栏同输入分位审计确认保留 `q0.995`（附着误报 `0.00%`、亚声速总误报 `1.37%`、`754` 跨音速联合召回 `94.91%`；旧 `max(M_loc)` 误报高达 `40.84%`）。
  - **剩余科学边界**：① 冻结尾迹教师 VJP 一致性不等同 RANS 梯度真值；② `PROWIM` 零样本阻力含自由转捩/翼尖安装正偏置（`221.5 cts`）；③ CRM/串列翼等跨拓扑多翼零样本趋势待 Stage D/E 核验。
  - **死代码与旧路径彻底清理（2026-12-24，零新功能实现）**：移除初代 P0 JAX 求解栈（8 个模块：`differentiable.py`、`kernel.py`、`half_native*.py`、`run_half_native.py`、`shed_groups.py`、`pressure_stencil.py`、`p1_closed_jax.py`，全仓彻底零 JAX 依赖）、5 个已被 PyTorch 主线替代的 `panel/` 旧原型模块（`p1_galerkin_solver.py`、`p1_solution_status.py`、`p1_implicit_adjoint.py`、`pressure_reconstruction_probe.py`、`pressure_recovery_ab.py`）、33 个 `tools/` 与 16 个 `tools/neural/` 一次性/旧版过渡脚本及 4 个孤立单测；将 `verification/issue92/` 中唯一现役的 5 个 `b3_*.json` 迁入 `verification/vspaero_bench/`（`test_issue92_b3_tools.py` 重命名为 `test_vspaero_bench_tools.py`，实现全仓零 `issue*`/`pr*` 目录）；清理其余 14 个零引用历史回执目录与 `verification/wake_filament/` 下 42 个旧快照（仅保留 `ribbon_kernel.json`）、15 项无引用旧 `cases/`、`archive/`、`patches/`、`runs/scratch/*`、315 个历史 `runs/web/*` 目录及全部 `__pycache__/`。
  - **参考基线与执行路径**：固定尾迹 v4 仅作对照，生产制标重新使用自由尾迹。
    1. **Track 1 — 固定尾迹 + DRY `SurfaceOperatorTrunk` + `features_v4` `(12,13,3)` + 纯五折 `fold_0` 历史对照与过拟合闭环（commits `3885c99`、`79f74ba`）**：
       - **架构 DRY**：`panel/neural/backbones.py` 抽离统一 `SurfaceOperatorTrunk`（`PanelSurrogateNet` / `AphynityCorrectionNet` / `DirectAeroNet` 复用）、单次 GEMM `NoTokenPhysicsSlice` 与 `fit_masked_zscore`；删除 5 处重复 `effective_cp_base`；`FEATURE_SCHEMA_V4` 精简为 `(12, 13, 3)`（4 通道简洁上游尾迹因果特征 + 5 通道 `PanelOutlet(cp, u_e, phi)`）。
       - **`fold_0` 固定尾迹 + 精确 VJP 预计算（`.58` GPU 0，`build_track1_cv5.py`，`3,875.0 s`，未放宽判据）**：总计划 `13,234` 洁净例五折隔离（`fold_0` 计划 `2,641`），严格验收 **`2,609 / 2,641 (98.79%)`**、**`valid_vjp = 2,609 / 2,609 (100.0%)`**。分集：`blendednet 1,887/1,887 (100.00%)`、`optiwing3d 168/168 (100.00%)`、`double_delta 457/472 (96.82%)`（`9` 例 `dd_182100-5WA` 原始 SU2 VTU 下翼面三角形折叠已隔离至 `mesh_failures.json` + `5` 例 $\alpha=18^\circ\text{–}19^\circ$ `max|Cp|>500` + `1` 例 `opt_ok=False`）、`mf_vortexnet 97/114 (85.09%)`（`17` 例 `pressure_kutta_rms~1e-13` 但严判 `gradient_relative<=1e-6` 未过，其中 `16` 例集中于极端 `sw75_naca0010`）。
       - **1 折过拟合容量核验（`20261224_track1_v4_fold0_overfit`，`is_oof=False`，非五折 OOF 泛化）**：① `AphynityCorrectionNet`（`hybrid_k3, W=96, 171,972` 参数，`60 ep, h1=0.05`）：`CL 0.0397→0.00565 | CD 229.1→13.50 cts (P95 48.76, p=13.25/f=3.12) | CMy 0.0458→0.00418 | Cp=0.0614 | Cf=0.00045 | taps=0.0860 | risk oob_r2=0.387`（较 Free-Wake `v3 fold_0` `13.7 cts / P95 55.3` 多纳入 `157` 例且 `P95 -11.8%`）；② `PanelSurrogateNet`（5 通道 `phi` + `gamma_te` + VJP + swap，`166,213` 参数，`60 ep`）：`cp_main=0.0823 | u_e=0.0329 | CL=0.0079 | CDp=9.73 cts | vjp_cos=0.930/0.897/0.932 (relL2=0.388)`，Exact→Fast 切换差 `CL=0.00466 / CD=9.32 cts (P95 37.11) / Cp=0.0498`，端到端 Fast `CL=0.00762 / CD=17.92 cts (P95 68.37) / Cp=0.0752`。权重与曲线已拷回本地 `models/{rans_head,panel_surrogate}/20261224_track1_v4_fold0_overfit/`。
    2. **Track 2 — 白盒求解器机制 4 + 可选机制 1（`dpanel_solver_v7` / `p1_galerkin_v7`）与 Web UI 双路径切换（commit `e799af2`）**：机制 4（`d75dba8`：内蕴 `geom_chord` 解耦与 U 型绕行桥接拦截）已合入；机制 1（近场 P1 双极子缓冲 + 远场无网格正则涡丝 `far_wake_v_inc` 入射-散射分裂、Oseen-Squire `squire_diffusion`）保留为显式 opt-in 实验模式，默认保持 `near_wake_mode="full_sheet"`、`squire_diffusion=0.0`（`.58` 182 点默认开启对照 `92/182→57/182`，已诚实记录负结果）。Web UI 所有非数据集算例（28 项基准 + `freeass:*`）已支持 **Track 1（固定尾迹 + 最新 RANS 头半模推理回映射）/ Track 2（白盒自由尾迹 `v7`）** 在线切换，并在 `.58` GPU 0 全量重算 `verification/concept_sweep/{design_convergence.json, benchmark_fields.npz}` 与 `verification/euler_tapered_wing/round_cap_comparison.json`（`89.4 s`）。
    3. **Track 3 — STAR 多翼**：100 条主清单仍为计划。带桨同机对照需要独立关桨基线、同盘区网格和 v5 滑流输入，白盒仍用相同无桨自由尾迹基线；不得将其称为可压缩带桨白盒求解。详见 [操作入口](S-A%20RANS/README.md)。
  - **历史参考：`20261224_fixed_v4_pilot`**（`.58` `111` 例单翼先导）：固定尾迹 `105/111 (94.59%)`（中位 `0.909 s`，较自由尾迹 `17.782 s` 快 `19.6×`），混合池 `max|r|=0.8125, max_VIF=4.707`。
  - **下一步**：优先复查 A04 2° 开桨与 D01 0°、5.5° 最终窗口失败，单列 D01 尾迹接触。先验证新构型的有效配对成本，另建自由尾迹五折，固定尾迹 v4 只作对照。白盒自由尾迹 `v13` 基准（[unified_mesh_freewake_v13.json](runs/verification/unified_mesh_freewake_v13.json)）：`13` 族 × `2` 种子 × `7` 角 `92/182 (50.55%)`（`1–2` 组 `59/84`, `3+` 组 `33/98`, 单调性 `26/26`, `CL corr=0.9999`, 中位 `24.65 s`），`3–6` 组强干扰多翼与近距斜撑 `strut_braced_multi_prop` 仍待进一步提升。
- 后续遗留：P2-2 规模扩展（10k+ 面级，暂缓）；P2-3 可微设计优化闭环（基于固定/冻结自由尾迹伴随 + 作动盘梯度）；`CD_pressure` AMR 指示量跨密度一致性；本地代理恢复后推送至 GitHub。

## 文档入口

| 文档 | 内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | 协作规范、单一环境、工程优先准则与两条主线共用的[研发判断与自我审查原则](AGENTS.md#研发判断与自我审查原则) |
| [docs/ROADMAP_P1.md](docs/ROADMAP_P1.md) | **P1 大迎角自由尾迹任务清单与 Astra 交接协议** |
| [docs/ROADMAP_P3_NEURAL.md](docs/ROADMAP_P3_NEURAL.md) | **P3 智能增广气动求解器架构与分阶段实施计划（待审阅）** |
| [docs/MODEL.md](docs/MODEL.md) | 数学模型、P1 离散、Kutta 闭合、力与 Trefftz、尾迹三轴架构、可微链 |
| [docs/NUMERICS.md](docs/NUMERICS.md) | 算子装配、非线性求解器、灾变门、反传内存、L1/L2 双层收敛判据 |
| [docs/INTERFACE.md](docs/INTERFACE.md) | 目录职责、生产调用链、自动外壁/放样/VJP 接口、字段与异常契约 |
| [docs/VALIDATION.md](docs/VALIDATION.md) | 微观/宏观测试、解析标模、概念扫角与 VSPAERO/Euler 对照入口 |
| [tools/web/README.md](tools/web/README.md) | 本地浏览器工作台使用与 API 说明 |
